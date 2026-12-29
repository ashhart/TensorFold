//! The actual Nemotron idle inventory with recorded allocations and residency callbacks.
const std = @import("std");
const t = std.testing;
const M = @import("metal");
const idle = @import("families/nemotron/idle_buffers.zig");
const Scratch = struct {
    h: M.Buffer,
    ones: ?M.Buffer,
    rows: usize = 8,
    fn init(d: M.Device) !Scratch {
        return .{ .h = try d.buffer(64, 0), .ones = try d.buffer(64, 0) };
    }
    pub fn deinit(s: *Scratch) void {
        s.h.deinit();
        if (s.ones) |b| b.deinit();
    }
};
const Wide = struct { s: Scratch, a: M.Buffer, ones: M.Buffer };
const Head = struct {
    scratch: Scratch,
    cat: M.Buffer,
    pub fn deinit(h: *Head) void {
        h.scratch.deinit();
        h.cat.deinit();
    }
};
const Pool = struct {
    conv: [1]M.Buffer,
    ssm: [1]M.Buffer,
    raw: [1]M.Buffer,
    dtraw: [1]M.Buffer,
    tree: M.Buffer,
    free: std.ArrayList(u32) = .empty,
    rids: std.ArrayList(i32) = .empty,
    slots: usize = 3,
    layers: usize = 1,
    pub fn deinit(p: *Pool) void {
        inline for (.{ "conv", "ssm", "raw", "dtraw" }) |name| @field(p, name)[0].deinit();
        p.tree.deinit();
        p.free.deinit(t.allocator);
        p.rids.deinit(t.allocator);
    }
};
const Caches = struct {
    n: usize = 0,
    pub fn count(c: Caches) usize {
        return c.n;
    }
};
const Model = struct { device: M.Device };
const Backend = struct {
    gpa: std.mem.Allocator = t.allocator,
    m: *Model,
    scratch: Scratch,
    wide: ?Wide,
    head: ?Head,
    pool: Pool,
    o: struct { streams: usize = 1 } = .{},
    caches: Caches = .{},
    pending: ?u8 = null,
    residency: ?M.ResidencySet.Follow,
    idle_transient: idle.Parking = .{},
    idle_slots: idle.Parking = .{},
    fail_drain: bool = false,
    pub fn drain(b: *Backend) !void {
        if (b.fail_drain) return error.PlantedDrain;
    }
    fn init(m: *Model, state: *M.State) !Backend {
        const d = m.device;
        var b: Backend = .{
            .m = m,
            .scratch = try Scratch.init(d),
            .wide = .{ .s = try Scratch.init(d), .a = try d.buffer(64, 0), .ones = try d.buffer(64, 0) },
            .head = .{ .scratch = try Scratch.init(d), .cat = try d.buffer(64, 0) },
            .pool = .{ .conv = .{try d.buffer(64, 0)}, .ssm = .{try d.buffer(64, 0)}, .raw = .{try d.buffer(64, 0)}, .dtraw = .{try d.buffer(64, 0)}, .tree = try d.buffer(64, 0) },
            .residency = state.follow(),
        };
        try b.pool.free.appendSlice(t.allocator, &.{ 2, 1 });
        try b.pool.rids.appendSlice(t.allocator, &.{ 2, 1, 0 });
        return b;
    }
    pub fn deinit(b: *Backend) void {
        idle.dropTransient(b);
        idle.dropSlots(b);
    }
};
test "Metal idle release: native scratch and unused pool leave residency and restore original shapes" {
    var state: M.State = .{};
    var m: Model = .{ .device = .{ .owner = &state } };
    var b = try Backend.init(&m, &state);
    defer b.deinit();
    const full = state.held;
    try idle.reclaim(&b, false);
    try t.expectEqual(@as(usize, 7), state.leaves);
    try t.expectEqual(full - 7 * 64, state.held);
    try t.expect(!b.idle_slots.parked);
    try idle.reclaim(&b, true);
    try t.expectEqual(@as(usize, 12), state.leaves);
    try t.expectEqual(@as(usize, 2 * 64), state.held); // immutable wide constants
    try idle.reclaim(&b, true);
    try t.expectEqual(@as(usize, 12), state.leaves);
    try idle.restore(&b);
    try t.expectEqual(full, state.held);
    try t.expectEqual(@as(usize, 12), state.joins);
    try t.expectEqualSlices(u32, &.{ 2, 1 }, b.pool.free.items);
    try t.expectEqualSlices(i32, &.{ 2, 1, 0 }, b.pool.rids.items);
    try t.expectEqual(@as(usize, 8), b.scratch.rows);
    for (b.scratch.ones.?.slice(f32, 16)) |v| try t.expectEqual(@as(f32, 1), v);
    for (b.pool.conv[0].bytes) |v| try t.expectEqual(@as(u8, 0), v);
}
test "Metal idle release: native live caches, pending snapshots and failed drains retain allocations" {
    var state: M.State = .{};
    var m: Model = .{ .device = .{ .owner = &state } };
    var b = try Backend.init(&m, &state);
    defer b.deinit();
    const full = state.held;
    b.caches.n = 1;
    try t.expectError(error.MetalLiveCaches, idle.reclaim(&b, true));
    b.caches.n = 0;
    b.pending = 1;
    try t.expectError(error.MetalLiveCaches, idle.reclaim(&b, true));
    b.pending = null;
    b.fail_drain = true;
    try t.expectError(error.PlantedDrain, idle.reclaim(&b, true));
    try t.expectEqual(full, state.held);
    try t.expectEqual(@as(usize, 0), state.leaves);
    b.fail_drain = false;
    _ = b.pool.free.pop();
    try t.expectError(error.MetalLiveSlots, idle.reclaim(&b, true));
    try t.expect(!b.idle_slots.parked);
}
test "Metal idle release: every native restoration allocation rolls back and remains retryable" {
    for (1..13) |offset| {
        var state: M.State = .{};
        var m: Model = .{ .device = .{ .owner = &state } };
        var b = try Backend.init(&m, &state);
        try idle.reclaim(&b, true);
        state.fail_at = state.calls + offset;
        try t.expectError(error.PlantedAllocation, idle.restore(&b));
        try t.expect(b.idle_transient.parked or b.idle_slots.parked);
        const partial = state.held;
        try t.expect(partial == 128 or partial == 128 + 5 * 64);
        state.fail_at = 0;
        try idle.restore(&b);
        b.deinit();
        try t.expectEqual(@as(usize, 0), state.held);
    }
}
test "Metal idle release: native inventory allocation failure retains buffers and parked teardown is exact" {
    var state: M.State = .{};
    var m: Model = .{ .device = .{ .owner = &state } };
    var b = try Backend.init(&m, &state);
    const full = state.held;
    var fail = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    b.gpa = fail.allocator();
    try t.expectError(error.OutOfMemory, idle.reclaim(&b, false));
    try t.expectEqual(full, state.held);
    b.gpa = t.allocator;
    try idle.reclaim(&b, true);
    b.deinit();
    try t.expectEqual(@as(usize, 0), state.held);
}
test "Metal idle release: native requests spaced under the grace keep scratch and slots resident" {
    const reclaim = @import("core/lane_idle_reclaim.zig");
    const activity = @import("core/lane_activity.zig");
    var state: M.State = .{};
    var m: Model = .{ .device = .{ .owner = &state } };
    var b = try Backend.init(&m, &state);
    defer b.deinit();
    const Hooks = struct {
        fn release(ctx: *anyopaque, slots: bool) !void {
            try idle.reclaim(@as(*Backend, @ptrCast(@alignCast(ctx))), slots);
        }
        fn restore(ctx: *anyopaque) !void {
            try idle.restore(@as(*Backend, @ptrCast(@alignCast(ctx))));
        }
    };
    const H = struct { idle_reclaim: ?reclaim.Owner, weight_release: ?activity.WeightRelease = null };
    var h: H = .{ .idle_reclaim = .{ .ctx = &b, .reclaim = Hooks.release, .restore = Hooks.restore } };
    const o = &h.idle_reclaim.?;
    const full = state.held;
    const allocations = state.calls;
    var now: i96 = 0;
    for (0..8) |_| {
        _ = try activity.restoreWork(&h, null);
        o.poll(now, true);
        now += 50 * std.time.ns_per_ms;
        const idle_at = now;
        o.poll(idle_at, false);
        now = idle_at + reclaim.grace_ns - 1;
        o.poll(now, false);
    }
    try t.expectEqual(@as(usize, 0), state.leaves);
    try t.expectEqual(@as(usize, 0), state.joins);
    try t.expectEqual(allocations, state.calls);
    try t.expectEqual(full, state.held);
    o.poll(now + 1, false);
    try t.expectEqual(@as(usize, 12), state.leaves);
    try t.expectEqual(@as(usize, 2 * 64), state.held);
    _ = try activity.restoreWork(&h, null);
    try t.expectEqual(@as(usize, 12), state.joins);
    try t.expectEqual(full, state.held);
}
