//! Cancel queue OOM-proof fallback and drain tests for LaneHost.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const ends = @import("lane_host_end.zig");

const Box = struct {
    finished: usize = 0,
    reason: ?api.Reason = null,

    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *@This() = @ptrCast(@alignCast(ctx));
        if (e.* == .finished) {
            b.finished += 1;
            b.reason = e.finished.reason;
        }
    }
};

const prompt = [_]u32{ 2, 7, 1, 8 };
const request: api.Request = .{ .prompt = &prompt, .max_tokens = 8 };

test "lane host: persistent cancel OOM buffers inline and still cancels queued and admitted jobs" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    const gpa = failing.allocator();
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 4 });
    defer host.stop();

    var boxes: [2]Box = .{ .{}, .{} };
    const e = host.engine();
    try e.submit(1, &request, .{ .ctx = &boxes[0], .event = Box.event });
    try e.submit(2, &request, .{ .ctx = &boxes[1], .event = Box.event });
    try host.admitted.append(gpa, host.queued.orderedRemove(0));

    // Arm persistent OOM BEFORE cancel(): heap cancels.append fails every time.
    failing.fail_index = failing.alloc_index;
    e.cancel(1);
    e.cancel(2);
    try std.testing.expectEqual(@as(usize, 0), host.cancels.items.len);
    try std.testing.expectEqual(@as(u8, 2), host.cancel_overflow_len);
    try std.testing.expect(!host.cancel_all_on_oom);
    try std.testing.expectEqual(@as(u64, 2), host.oom_cancel_fallbacks.load(.monotonic));
    try std.testing.expect(ends.hasPendingCancels(&host));
    try std.testing.expect(ends.cancelPending(&host, 1));
    try std.testing.expect(ends.cancelPending(&host, 2));

    // Still under persistent OOM, draining cancels ends both admitted and queued jobs cleanly.
    ends.takeCancels(&host);
    failing.fail_index = std.math.maxInt(usize);

    for (&boxes) |*b| {
        try std.testing.expectEqual(@as(usize, 1), b.finished);
        try std.testing.expectEqual(api.Reason.cancelled, b.reason.?);
    }
    try std.testing.expectEqual(@as(usize, 0), host.queued.items.len + host.admitted.items.len + host.cancels.items.len);
    try std.testing.expectEqual(@as(u8, 0), host.cancel_overflow_len);
    try std.testing.expect(!ends.hasPendingCancels(&host));
}

test "lane host: >16 distinct OOM cancels latch cancel_all_on_oom and cancel active jobs without allocation" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    const gpa = failing.allocator();
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 4 });
    defer host.stop();

    var boxes: [2]Box = .{ .{}, .{} };
    const e = host.engine();
    try e.submit(1, &request, .{ .ctx = &boxes[0], .event = Box.event });
    try e.submit(2, &request, .{ .ctx = &boxes[1], .event = Box.event });
    try host.admitted.append(gpa, host.queued.orderedRemove(0));

    failing.fail_index = failing.alloc_index;
    // Duplicate cancels of the same id deduplicate without latching cancel_all_on_oom.
    for (0..20) |_| e.cancel(100);
    try std.testing.expectEqual(@as(u8, 1), host.cancel_overflow_len);
    try std.testing.expect(!host.cancel_all_on_oom);

    // Fill the remaining 15 slots, then overflow with a 17th distinct id.
    for (101..116) |id| e.cancel(id);
    try std.testing.expectEqual(@as(u8, 16), host.cancel_overflow_len);
    try std.testing.expect(!host.cancel_all_on_oom);
    e.cancel(116);
    try std.testing.expect(host.cancel_all_on_oom);
    try std.testing.expect(ends.cancelPending(&host, 1));
    try std.testing.expect(ends.cancelPending(&host, 2));

    ends.takeCancels(&host);
    failing.fail_index = std.math.maxInt(usize);

    for (&boxes) |*b| {
        try std.testing.expectEqual(@as(usize, 1), b.finished);
        try std.testing.expectEqual(api.Reason.cancelled, b.reason.?);
    }
    try std.testing.expect(!host.cancel_all_on_oom);
    try std.testing.expectEqual(@as(u8, 0), host.cancel_overflow_len);
    try std.testing.expectEqual(@as(usize, 0), host.queued.items.len + host.admitted.items.len);

    // Host must not be poisoned: a fresh request submitted after cancel_all_on_oom drains admits and completes cleanly.
    var fresh: Box = .{};
    const fresh_req: api.Request = .{ .prompt = &prompt, .max_tokens = 2 };
    try e.submit(999, &fresh_req, .{ .ctx = &fresh, .event = Box.event });
    try std.testing.expect(host.admitOne());
    for (0..16) |_| {
        if (fresh.finished > 0) break;
        try host.core.step();
        ends.deliverPending(&host);
    }
    try std.testing.expectEqual(@as(usize, 1), fresh.finished);
    try std.testing.expectEqual(api.Reason.length, fresh.reason.?);
    try std.testing.expectEqual(@as(usize, 0), host.queued.items.len + host.admitted.items.len);
}
