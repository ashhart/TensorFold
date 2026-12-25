//! ERNIE 5.5's flags on CUDA: unset takes the reader's default, and blank or invalid values are refused.
const std = @import("std");
const e = @import("environment.zig");
const t = std.testing;
const name = "TF_ERNIE55_CONFIDENCE";

test "environment: TF_ERNIE55_BATCH_FFN defaults on and rejects blank or padded flags" {
    const key = "TF_ERNIE55_BATCH_FFN";
    try t.expect(!e.rule(key).blank_default);
    for ([_]?[]const u8{ null, "0", "1" }, [_]bool{ true, false, true }) |raw, on| {
        try t.expectEqual(on, try e.value(bool, key, raw, true));
        try t.expect(try e.refusal(t.allocator, One{ .raw = raw, .setting = key }, .{ .cuda = true }) == null);
    }
    for ([_][]const u8{ "", " ", "\t", "01", " 1", "1 ", "true", "off", "2", "1\n" }) |raw|
        try t.expectError(error.InvalidEnvironment, e.value(bool, key, raw, true));
}

const One = struct {
    raw: ?[]const u8,
    setting: []const u8 = name,
    pub fn get(v: One, key: []const u8) ?[]const u8 {
        return if (std.mem.eql(u8, key, v.setting)) v.raw else null;
    }
};

test "environment: TF_ERNIE55_L2PF takes 0 or 1 over either default, with blank and padded flags refused" {
    const key = "TF_ERNIE55_L2PF";
    try t.expect(!e.rule(key).blank_default);
    for ([_]?[]const u8{ null, "0", "1" }, [_]?bool{ null, false, true }) |raw, on| {
        for ([_]bool{ false, true }) |default| try t.expectEqual(on orelse default, try e.value(bool, key, raw, default));
        try t.expect(try e.refusal(t.allocator, One{ .raw = raw, .setting = key }, .{ .cuda = true }) == null);
    }
    for ([_][]const u8{ "", " ", "\t", "\r\n", "2", "true", "on", "yes", "false", "off", "01", "00", " 1", "1 ", "0\n", "\t0" }) |raw| {
        try t.expectError(error.InvalidEnvironment, e.value(bool, key, raw, true));
        const why = (try e.refusal(t.allocator, One{ .raw = raw, .setting = key }, .{ .cuda = true })) orelse return error.MissingRefusal;
        defer t.allocator.free(why);
        try t.expect(std.mem.startsWith(u8, why, key));
    }
    try t.expect(try e.refusal(t.allocator, One{ .raw = "on", .setting = key }, .{ .metal = true }) == null);
}

test "environment: TF_ERNIE55_CONFIDENCE is on when unset or 1, off at 0, and blank or other text is refused" {
    // the reader's own default: unset is on, 0 skips the confidence head
    try t.expectEqual(true, try e.value(bool, name, null, true));
    try t.expectEqual(false, try e.value(bool, name, "0", true));
    try t.expectEqual(true, try e.value(bool, name, "1", true));
    try t.expect(!e.rule(name).blank_default);
    // blank never falls back to a default, and no word, padded or multi-digit form is accepted
    for ([_][]const u8{ "", " ", "\t", "\r\n", "2", "true", "on", "yes", "false", "off", "01", "00", " 1", "1 ", "0\n", "\t0" }) |raw|
        try t.expectError(error.InvalidEnvironment, e.value(bool, name, raw, true));
    for ([_][]const u8{ "", " ", "\t", "\r\n", "on", " 1", "1 ", "2" }) |raw| {
        const why = (try e.refusal(t.allocator, One{ .raw = raw }, .{ .cuda = true })).?;
        defer t.allocator.free(why);
        try t.expect(std.mem.indexOf(u8, why, name) != null);
    }
    try t.expect(try e.refusal(t.allocator, One{ .raw = null }, .{ .cuda = true }) == null);
    try t.expect(try e.refusal(t.allocator, One{ .raw = "0" }, .{ .cuda = true }) == null);
    try t.expect(try e.refusal(t.allocator, One{ .raw = "1" }, .{ .cuda = true }) == null);
    // a CUDA setting: a Metal start does not check it
    try t.expect(try e.refusal(t.allocator, One{ .raw = "on" }, .{ .metal = true }) == null);
}

test "environment: ERNIE confidence blank rejection reaches the actual reader and named startup" {
    for ([_][]const u8{ "", " ", "\t", " \t\r\n", "junk" }) |raw| {
        try t.expectError(error.InvalidEnvironment, e.value(bool, name, raw, true));
        const why = (try e.refusal(t.allocator, One{ .raw = raw }, .{ .cuda = true })) orelse return error.MissingRefusal;
        defer t.allocator.free(why);
        try t.expect(std.mem.startsWith(u8, why, name));
    }
}
