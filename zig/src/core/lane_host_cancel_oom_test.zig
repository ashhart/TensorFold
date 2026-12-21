//! Cancel queue OOM resilience and visibility tests for LaneHost.
const std = @import("std");
const lanes = @import("lanes");
const LaneHost = @import("lane_host.zig").LaneHost;

const FailOnceAllocator = struct {
    child: std.mem.Allocator,
    failed: bool = false,

    fn allocator(self: *FailOnceAllocator) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free },
        };
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *FailOnceAllocator = @ptrCast(@alignCast(ctx));
        if (!self.failed) {
            self.failed = true;
            return null;
        }
        return self.child.rawAlloc(len, alignment, ret_addr);
    }

    fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *FailOnceAllocator = @ptrCast(@alignCast(ctx));
        return self.child.rawResize(memory, alignment, new_len, ret_addr);
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *FailOnceAllocator = @ptrCast(@alignCast(ctx));
        return self.child.rawRemap(memory, alignment, new_len, ret_addr);
    }

    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *FailOnceAllocator = @ptrCast(@alignCast(ctx));
        self.child.rawFree(memory, alignment, ret_addr);
    }
};

test "lane host: cancel retries once on transient OOM" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{}, 1, 0);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var fail_once: FailOnceAllocator = .{ .child = gpa };
    var host = LaneHost.init(fail_once.allocator(), std.testing.io, &core, .{ .lanes = 1 });
    defer host.cancels.deinit(fail_once.allocator());
    host.engine().cancel(42);
    try std.testing.expect(fail_once.failed);
    try std.testing.expectEqual(@as(usize, 1), host.cancels.items.len);
    try std.testing.expectEqual(@as(u64, 42), host.cancels.items[0]);
    try std.testing.expectEqual(@as(u64, 0), host.dropped_cancels.load(.monotonic));
}

test "lane host: persistent cancel OOM increments dropped_cancels instead of silent swallow" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{}, 1, 0);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = 0 });
    var host = LaneHost.init(failing.allocator(), std.testing.io, &core, .{ .lanes = 1 });
    defer host.cancels.deinit(failing.allocator());
    host.engine().cancel(99);
    try std.testing.expectEqual(@as(usize, 0), host.cancels.items.len);
    try std.testing.expectEqual(@as(u64, 1), host.dropped_cancels.load(.monotonic));
}
