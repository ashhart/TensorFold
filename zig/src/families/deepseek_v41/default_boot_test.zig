//! An absent source must not touch policy state, allocate, load a kernel or access a multi-rank plan socket.
const std = @import("std");
const tp = @import("tp");
const boot = @import("glp_boot.zig");
const Plan = @import("glp_plan.zig").Plan;
const Model = struct {
    cfg: struct { hidden: u32 = 5120, layers: u32 = 40 } = .{},
    glp: ?Plan = null,
    glp_policy: [8]i64 = @splat(77),
    session: struct { plan: tp.planlink.PlanLink },
    driver: u8 = 0,
    kernels: struct {
        pub fn loadGlp(_: *@This(), _: *u8) !void {
            return error.UnexpectedKernelLoad;
        }
    } = .{},
};
test "default path: no-file multi-rank boot performs no policy exchange or receipt write" {
    for ([_]usize{ 2, 4 }) |world| for (0..world) |rank| {
        var m: Model = .{ .session = .{ .plan = tp.planlink.PlanLink.init(@intCast(rank), @intCast(world), @splat(-1)) } };
        try boot.open(&m, std.testing.failing_allocator, null, false);
        try std.testing.expectEqual(@as([8]i64, @splat(77)), m.glp_policy);
        try std.testing.expect(m.glp == null);
    };
}
