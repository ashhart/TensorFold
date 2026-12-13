//! TF_ERNIE55_CONFIDENCE through the registry: off unless exactly 1, blank and other text refused at a CUDA start.
const std = @import("std");
const e = @import("environment.zig");
const t = std.testing;
const name = "TF_ERNIE55_CONFIDENCE";

const One = struct {
    raw: ?[]const u8,
    pub fn get(v: One, key: []const u8) ?[]const u8 {
        return if (std.mem.eql(u8, key, name)) v.raw else null;
    }
};

test "environment: TF_ERNIE55_CONFIDENCE is off when unset or 0, on only at 1, and blank or other text is refused" {
    // the reader's own default: unset is off, so no confidence head is read and no verify row is priced by it
    try t.expectEqual(false, try e.value(bool, name, null, false));
    try t.expectEqual(false, try e.value(bool, name, "0", false));
    try t.expectEqual(true, try e.value(bool, name, "1", false));
    try t.expect(!e.rule(name).blank_default);
    // blank never falls back to a default, and no word, padded or multi-digit form turns the head on
    for ([_][]const u8{ "", " ", "\t", "\r\n", "2", "true", "on", "yes", "false", "off", "01", "00", " 1", "1 ", "0\n", "\t0" }) |raw|
        try t.expectError(error.InvalidEnvironment, e.value(bool, name, raw, false));
    for ([_][]const u8{ "", " ", "\t", "\r\n", "on", " 1", "1 ", "2" }) |raw| {
        const why = (try e.refusal(t.allocator, One{ .raw = raw }, .{ .cuda = true })).?;
        defer t.allocator.free(why);
        try t.expect(std.mem.indexOf(u8, why, name) != null);
    }
    try t.expect(try e.refusal(t.allocator, One{ .raw = null }, .{ .cuda = true }) == null);
    try t.expect(try e.refusal(t.allocator, One{ .raw = "1" }, .{ .cuda = true }) == null);
    // a CUDA setting: a Metal start does not check it
    try t.expect(try e.refusal(t.allocator, One{ .raw = "on" }, .{ .metal = true }) == null);
}

test "environment: ERNIE confidence blank rejection reaches the actual reader and named startup" {
    for ([_][]const u8{ "", " ", "\t", " \t\r\n", "junk" }) |raw| {
        try t.expectError(error.InvalidEnvironment, e.value(bool, name, raw, false));
        const why = (try e.refusal(t.allocator, One{ .raw = raw }, .{ .cuda = true })) orelse return error.MissingRefusal;
        defer t.allocator.free(why);
        try t.expect(std.mem.startsWith(u8, why, name));
    }
}
