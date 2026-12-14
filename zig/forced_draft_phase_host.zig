//! Both generated family selectors exercise the shared production reader and owned phase table.
const std = @import("std");
const phase = @import("rope_freq").phase;
const env = @import("sys").environment;
const Driver = struct { uploads: usize = 0, frees: usize = 0 };
const Device = struct {
    pub const DeviceBuffer = struct {
        owner: *Driver,
        ptr: u64,
        data: []u8,
        pub fn fromHost(d: *Driver, input: []const u8) !@This() {
            const data = try std.testing.allocator.dupe(u8, input);
            d.uploads += 1;
            return .{ .owner = d, .ptr = @intFromPtr(data.ptr), .data = data };
        }
        pub fn free(b: *@This()) void {
            b.owner.frees += 1;
            std.testing.allocator.free(b.data);
        }
    };
};
pub fn check(raw: ?[]const u8) !void {
    const expected = if (raw) |v| std.mem.eql(u8, v, "1") else false;
    const enabled = try env.value(bool, "TF_DRAFT_ROPE_EXACT", raw, false);
    try std.testing.expectEqual(expected, enabled);
    var driver: Driver = .{};
    var table = try phase.device.CudaTable(Device).init(std.testing.allocator, &driver, 7, 8, 1e7, enabled);
    defer table.deinit();
    try std.testing.expectEqual(@as(usize, @intFromBool(expected)), driver.uploads);
    if (expected) {
        try std.testing.expectEqual(@as(usize, 7 * 8 * 4), table.bytes());
        const bytes = table.buffer.?.data;
        try std.testing.expectEqual(@as(u32, 0x3f800000), std.mem.readInt(u32, bytes[0..4], .little));
        try std.testing.expectEqual(@as(u32, 0), std.mem.readInt(u32, bytes[4..8], .little));
        try std.testing.expectEqual(@as(u32, 0x3f0a5140), std.mem.readInt(u32, bytes[32..36], .little));
        try std.testing.expectEqual(@as(u32, 0x3f576aa4), std.mem.readInt(u32, bytes[36..40], .little));
    } else {
        try std.testing.expectEqual(@as(u64, 0), table.ptr());
        try std.testing.expectEqual(@as(usize, 0), table.bytes());
    }
    table.deinit();
    try std.testing.expectEqual(driver.uploads, driver.frees);
    table.deinit();
    try std.testing.expectEqual(driver.uploads, driver.frees);
}
test "forced drafter phase: unset, off and on select actual owned tables; malformed settings refuse" {
    try check(null);
    try check("0");
    try check("1");
    try std.testing.expectError(error.InvalidEnvironment, check("typo"));
}
