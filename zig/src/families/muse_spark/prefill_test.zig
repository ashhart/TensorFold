const std = @import("std");
const lanes = @import("lanes");
const native = @import("native.zig");

test "muse prefill: cancellation keeps a completed prefix for exact resume" {
    const Kept = struct {
        at: u32 = 0,
        fn interrupted(ctx: *anyopaque, _: *lanes.Stream, at: u32) void {
            const k: *@This() = @ptrCast(@alignCast(ctx));
            k.at = at;
        }
        fn cancelled(_: *anyopaque) bool {
            return true;
        }
    };
    var snap: Kept = .{};
    var s = try lanes.Stream.init(std.testing.allocator, .{ .id = "stopped", .prompt = &.{ 3, 1, 4, 1, 5, 9 }, .max_new = 1, .reuse = .{ .hook = .{ .ptr = &snap, .at = Kept.interrupted, .interrupted = Kept.interrupted } }, .cancel_check = .{ .ptr = &snap, .check = Kept.cancelled } });
    defer s.deinit(std.testing.allocator);
    try std.testing.expectError(error.Cancelled, native.Lanes.cancelledPrefix(&s, 2));
    try std.testing.expectEqual(@as(u32, 2), snap.at);
}
