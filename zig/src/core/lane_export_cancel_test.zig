//! A handoff request cancelled by its cut captures no export: the producer holds no state for a decoder that is gone.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const rt = @import("lane_remote_test.zig");
const t = std.testing;

/// A cancel check that turns on at its second look: the fake's pass check is the first, the export's the second.
const Late = struct {
    looks: u32 = 0,
    done: std.atomic.Value(bool) = .init(false),
    reason: ?api.Reason = null,

    fn check(ptr: *anyopaque) bool {
        const l: *Late = @ptrCast(@alignCast(ptr));
        l.looks += 1;
        return l.looks > 1;
    }

    fn hook(ctx: *anyopaque, s: *lanes.Stream, n: usize) void {
        if (n == 0) s.cancel_check = .{ .ptr = ctx, .check = check };
    }

    fn event(ctx: *anyopaque, _: api.Id, ev: *const api.Event) void {
        const l: *Late = @ptrCast(@alignCast(ctx));
        switch (ev.*) {
            .finished => |f| {
                l.reason = f.reason;
                l.done.store(true, .release);
            },
            else => {},
        }
    }
};

fn handoff(late: ?*Late, e: *rt.Exp) !void {
    var cfg = try lanes.Config.init(t.allocator, .{}, 1, 0);
    defer cfg.deinit(t.allocator);
    var seen: Late = .{};
    var fake: lanes.fake.Fake = .{ .gpa = t.allocator, .prefill_hook = if (late != null) Late.hook else null, .prefill_hook_ctx = &seen };
    defer fake.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(t.allocator, &cfg, fake.backend(), clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(t.allocator, t.io, &core, .{ .lanes = 1 });
    e.fake = &fake;
    host.handoff.exporter = e.exporter();
    try host.start();
    defer host.stop();
    try host.engine().submit(1, &.{ .prompt = &rt.six, .max_tokens = 8, .handoff = rt.id }, .{ .ctx = &seen, .event = Late.event });
    const until = std.Io.Clock.awake.now(t.io).toNanoseconds() + 5 * std.time.ns_per_s;
    while (!seen.done.load(.acquire)) {
        if (std.Io.Clock.awake.now(t.io).toNanoseconds() > until) return error.ExportFixtureTimeout;
        try std.Io.sleep(t.io, .fromMilliseconds(1), .awake);
    }
    if (late) |l| l.* = seen;
}

test "handoff: a request cancelled by its cut takes no snapshot and exports nothing" {
    var live: rt.Exp = .{};
    try handoff(null, &live);
    try t.expectEqual(@as(?usize, 5), live.tokens); // the control: not cancelled, exported at its cut

    var gone: rt.Exp = .{};
    var late: Late = .{};
    try handoff(&late, &gone);
    try t.expectEqual(api.Reason.cancelled, late.reason.?);
    try t.expectEqual(@as(?usize, null), gone.tokens); // no snapshot was taken, none handed to the exporter
    try t.expectEqual(@as(?usize, null), gone.kept);
}

const CancelBeforeCut = struct {
    releases: u32 = 0,
    reason: ?api.Reason = null,
    done: std.atomic.Value(bool) = .init(false),

    fn check(_: *anyopaque) bool {
        return true;
    }

    fn onPrefill(ctx: *anyopaque, s: *lanes.Stream, _: usize) void {
        s.cancel_check = .{ .ptr = ctx, .check = check };
    }

    fn onRelease(ctx: *anyopaque, _: *lanes.Stream) void {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        self.releases += 1;
    }

    fn onEvent(ctx: *anyopaque, _: api.Id, ev: *const api.Event) void {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        switch (ev.*) {
            .finished => |f| {
                self.reason = f.reason;
                self.done.store(true, .release);
            },
            else => {},
        }
    }
};

fn cancelDuringPrefill(chunked: bool) !void {
    var cfg = try lanes.Config.init(t.allocator, .{}, 1, 0);
    defer cfg.deinit(t.allocator);
    var state: CancelBeforeCut = .{};
    var fake: lanes.fake.Fake = .{
        .gpa = t.allocator,
        .prefill_chunks = 3,
        .prefill_hook = CancelBeforeCut.onPrefill,
        .prefill_hook_ctx = &state,
        .release_hook = CancelBeforeCut.onRelease,
        .release_hook_ctx = &state,
    };
    defer fake.deinit();
    var clock: lanes.fake.FixedClock = .{};
    const be = if (chunked) fake.stepped() else fake.backend();
    var core = lanes.Engine.init(t.allocator, &cfg, be, clock.clock());
    defer core.deinit();
    var exp: rt.Exp = .{ .fake = &fake };
    var host = api.LaneHost.init(t.allocator, t.io, &core, .{ .lanes = 1 });
    host.handoff.exporter = exp.exporter();
    try host.start();
    defer host.stop();
    try host.engine().submit(1, &.{ .prompt = &rt.six, .max_tokens = 8, .handoff = rt.id }, .{ .ctx = &state, .event = CancelBeforeCut.onEvent });
    const until = std.Io.Clock.awake.now(t.io).toNanoseconds() + 5 * std.time.ns_per_s;
    while (!state.done.load(.acquire)) {
        if (std.Io.Clock.awake.now(t.io).toNanoseconds() > until) return error.ExportFixtureTimeout;
        try std.Io.sleep(t.io, .fromMilliseconds(1), .awake);
    }
    try t.expectEqual(api.Reason.cancelled, state.reason.?);
    try t.expectEqual(@as(u32, 1), exp.calls);
    try t.expect(exp.why != null);
    try t.expectEqual(@as(?usize, null), exp.tokens);
    try t.expectEqual(@as(u32, 1), state.releases);
}

test "handoff: cancelling during whole or chunked prefill notifies exporter once and releases backend once" {
    try cancelDuringPrefill(false);
    try cancelDuringPrefill(true);
}
