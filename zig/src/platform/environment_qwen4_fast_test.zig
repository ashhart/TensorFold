//! Fast projections are explicitly requested with strict values before either backend starts.
const std = @import("std");
const e = @import("environment.zig");
const t = std.testing;
const Fixture = struct {
    raw: ?[]const u8,
    pub fn get(f: @This(), name: []const u8) ?[]const u8 {
        return if (std.mem.eql(u8, name, "TF_QWEN4_FAST_PROJ")) f.raw else null;
    }
};
test "environment: Qwen4 fast projections refuse blank at the actual reader and named startup" {
    const name = "TF_QWEN4_FAST_PROJ";
    try t.expect(!try e.value(bool, name, null, false));
    try t.expect(!try e.value(bool, name, "0", false));
    try t.expect(try e.value(bool, name, "1", false));
    for ([_]?[]const u8{ null, "0", "1" }) |raw|
        try t.expect((try e.refusal(t.allocator, Fixture{ .raw = raw }, .{ .cuda = true, .metal = true })) == null);
    for ([_][]const u8{ "", " ", "\t", " \t\r\n", "2", "true", "on", " 1", "1 " }) |raw| {
        try t.expectError(error.InvalidEnvironment, e.value(bool, name, raw, false));
        try t.expectError(error.InvalidEnvironment, e.checkScope(.common, Fixture{ .raw = raw }));
        for ([_]e.Flags{ .{ .cuda = true }, .{ .metal = true } }) |flags| {
            const why = (try e.refusal(t.allocator, Fixture{ .raw = raw }, flags)) orelse return error.MissingNamedRefusal;
            defer t.allocator.free(why);
            try t.expect(std.mem.startsWith(u8, why, name));
        }
    }
}
