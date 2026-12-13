//! The real typed reader and HIP startup validator agree on the strict head-screen selector.
const std = @import("std");
const e = @import("environment.zig");
const t = std.testing;
const One = struct {
    raw: ?[]const u8,
    pub fn get(v: One, name: []const u8) ?[]const u8 {
        return if (std.mem.eql(u8, name, "TF_HIP_HEAD_SCREEN")) v.raw else null;
    }
};
test "environment: HIP head screen rejects blank and junk at the reader and named startup" {
    const name = "TF_HIP_HEAD_SCREEN";
    try t.expect(!try e.value(bool, name, null, false));
    try t.expect(!try e.value(bool, name, "0", false));
    try t.expect(try e.value(bool, name, "1", false));
    for ([_]?[]const u8{ null, "0", "1" }) |raw|
        try t.expect((try e.refusal(t.allocator, One{ .raw = raw }, .{ .hip = true })) == null);
    for ([_][]const u8{ "", " ", "\t", " \t\r\n", "2", "on", "true", " 1", "1 " }) |raw| {
        try t.expectError(error.InvalidEnvironment, e.value(bool, name, raw, false));
        try t.expectError(error.InvalidEnvironment, e.checkScope(.hip, One{ .raw = raw }));
        const why = (try e.refusal(t.allocator, One{ .raw = raw }, .{ .hip = true })) orelse return error.MissingRefusal;
        defer t.allocator.free(why);
        try t.expect(std.mem.startsWith(u8, why, name));
    }
}
