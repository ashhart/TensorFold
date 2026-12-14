//! TF_CUDA_HOST_KV_PAGING: exactly 0 or 1; unset is 0, and blank, padded or other text is refused by name.
const std = @import("std");

pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_CUDA_HOST_KV_PAGING", .raw = "0", .n = 0 },
        .{ .name = "TF_CUDA_HOST_KV_PAGING", .raw = "1", .n = 1 },
    };
}

const Probe = struct {
    raw: ?[]const u8,
    pub fn get(p: Probe, name: []const u8) ?[]const u8 {
        return if (std.mem.eql(u8, name, "TF_CUDA_HOST_KV_PAGING")) p.raw else null;
    }
};

test "TF_CUDA_HOST_KV_PAGING: unset, 0 and 1 parse; blank, padded and word values are refused by name" {
    const e = @import("environment.zig");
    const t = std.testing;
    const name = "TF_CUDA_HOST_KV_PAGING";
    try t.expect(!try e.value(bool, name, null, false));
    try t.expect(!try e.value(bool, name, "0", false));
    try t.expect(try e.value(bool, name, "1", false));
    try t.expect((try e.refusal(t.allocator, Probe{ .raw = null }, .{ .cuda = true })) == null);
    for ([_][]const u8{ "0", "1" }) |raw| try t.expect((try e.refusal(t.allocator, Probe{ .raw = raw }, .{ .cuda = true })) == null);
    for ([_][]const u8{ "", " ", "\t", " 1", "1 ", "01", "2", "true", "yes", "on" }) |raw| {
        try t.expectError(error.InvalidEnvironment, e.parse(name, raw));
        const why = (try e.refusal(t.allocator, Probe{ .raw = raw }, .{ .cuda = true })).?;
        defer t.allocator.free(why);
        try t.expect(std.mem.startsWith(u8, why, name ++ "=\""));
        try t.expect(std.mem.indexOf(u8, why, "expected 0 or 1") != null);
    }
}
