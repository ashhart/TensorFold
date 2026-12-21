//! --decode-gap by visit and served: whole chunks at the backend's own cuts, decoders waiting the gap at most.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const fill = @import("lane_host_fill.zig");
const rig_file = @import("lane_host_between_rig.zig");
const Rig = rig_file.Rig;

const long_rows = 2048;
const long_lead = 100;
const hour_ms: u32 = 3_600_000;

const Setup = struct { gap_ms: u32 = 0, bound: u32 = 0, budget: u64 = 0, p: f64 = 1, decoders: usize = 1, slow: bool = false };

/// Wait for the host's awake clock: a short sleep can return before 2 ms elapse.
fn slowCall(_: *anyopaque, _: *lanes.Stream, _: usize) void {
    const began = std.Io.Clock.awake.now(std.testing.io);
    for (0..1000) |_| {
        std.Io.sleep(std.testing.io, .fromMilliseconds(2), .awake) catch @panic("sleep failed");
        const elapsed = began.durationTo(std.Io.Clock.awake.now(std.testing.io)).toNanoseconds();
        if (elapsed >= 2 * std.time.ns_per_ms) return;
    }
    @panic("awake clock did not advance by 2 ms");
}

fn sink(_: *anyopaque, _: api.Id, _: *const api.Event) void {}

/// One visit with live `decoders` and a long prompt admitted: the long prompt's calls, and its rows after.
fn oneVisit(setup: Setup) !struct { calls: usize, rows: u32 } {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var rig: Rig = .init(gpa);
    defer rig.target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, rig.backend(true), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 6, .prefill_step = 16, .decode_gap_ms = setup.gap_ms });
    host.between_rows = setup.bound;
    host.share = .{ .p = setup.p, .rows = setup.budget };
    defer {
        @import("lane_host_end.zig").closeAll(&host);
        host.stop();
    }
    const leads = [_][4]u32{ .{ 3, 1, 4, 1 }, .{ 2, 7, 1, 8 } };
    var decoders: [2]api.Request = undefined;
    for (decoders[0..setup.decoders], leads[0..setup.decoders], 0..) |*d, *p, i| {
        d.* = .{ .prompt = p, .max_tokens = 64, .drafts = false };
        try host.engine().submit(@intCast(1 + i), d, .{ .ctx = &host, .event = sink });
        try std.testing.expect(host.admitOne());
        while (host.filling.items.len > 0) _ = fill.step(&host, 0);
    }
    var rows: [long_rows]u32 = undefined;
    for (&rows, 0..) |*t, k| t.* = @intCast(k % 7 + 2);
    rows[0] = long_lead;
    const long: api.Request = .{ .prompt = &rows, .max_tokens = 8, .drafts = false };
    try host.engine().submit(10, &long, .{ .ctx = &host, .event = sink });
    try std.testing.expect(host.admitOne());
    rig.n = 0;
    if (setup.slow) {
        rig.target.prefill_hook = slowCall;
        rig.target.prefill_hook_ctx = &rig;
    }
    fill.run(&host);
    for (rig.calls[0..rig.n]) |c| try std.testing.expectEqual(@as(u32, 0), c.cap); // the backend's own cuts
    var filled: u32 = long_rows; // a prompt that left the filling list was filled whole
    for (host.filling.items) |j| if (j.stream.prompt()[0] == long_lead) {
        filled = j.stream.fill_at.load(.monotonic);
    };
    return .{ .calls = rig.n, .rows = filled };
}

test "decode gap: off is main's one chunk a visit; a gap no chunk reaches fills the prompt in one visit" {
    const off = try oneVisit(.{});
    try std.testing.expectEqual(@as(usize, 1), off.calls);
    try std.testing.expectEqual(@as(u32, 16), off.rows);
    const wide = try oneVisit(.{ .gap_ms = hour_ms });
    try std.testing.expectEqual(@as(usize, long_rows / 16), wide.calls);
    try std.testing.expectEqual(@as(u32, long_rows), wide.rows);
}

test "decode gap: a gap spent by the first chunk yields after it; the first chunk always runs" {
    const tight = try oneVisit(.{ .gap_ms = 1, .slow = true });
    try std.testing.expectEqual(@as(usize, 1), tight.calls);
    try std.testing.expectEqual(@as(u32, 16), tight.rows);
}

test "decode gap: nothing decoding is main's visit; a time share's debt still ends it" {
    try std.testing.expectEqual(@as(u32, 16), (try oneVisit(.{ .gap_ms = hour_ms, .decoders = 0 })).rows);
    try std.testing.expectEqual(@as(u32, 16), (try oneVisit(.{ .gap_ms = hour_ms, .p = 0.5 })).rows);
    try std.testing.expectEqual(@as(u32, long_rows), (try oneVisit(.{ .gap_ms = hour_ms, .decoders = 2 })).rows);
}

test "decode gap: a row bound or a row budget beside the gap stops the visit first" {
    try std.testing.expectEqual(@as(u32, 64), (try oneVisit(.{ .gap_ms = hour_ms, .bound = 64 })).rows);
    try std.testing.expectEqual(@as(u32, 32), (try oneVisit(.{ .gap_ms = hour_ms, .budget = 40 })).rows);
    try std.testing.expectEqual(@as(u32, 16), (try oneVisit(.{ .gap_ms = hour_ms, .budget = 8 })).rows);
}

/// Each request's tokens and reason, served on the host's own thread.
const Log = struct {
    mutex: std.Io.Mutex = .init,
    tokens: [5]std.ArrayList(u32) = @splat(.empty),
    reasons: [5]?api.Reason = @splat(null),
    done: usize = 0,

    fn event(ctx: *anyopaque, id: api.Id, e: *const api.Event) void {
        const o: *Log = @ptrCast(@alignCast(ctx));
        o.mutex.lockUncancelable(std.testing.io);
        defer o.mutex.unlock(std.testing.io);
        switch (e.*) {
            .tokens => |t| o.tokens[@intCast(id)].appendSlice(std.testing.allocator, t) catch @panic("oom"),
            .finished => |f| {
                o.reasons[@intCast(id)] = f.reason;
                o.done += 1;
            },
            else => {},
        }
    }

    fn wait(o: *Log, ms: i64, comptime ready: fn (*const Log) bool) !void {
        const t0 = std.Io.Clock.awake.now(std.testing.io);
        while (true) {
            o.mutex.lockUncancelable(std.testing.io);
            const ok = ready(o);
            o.mutex.unlock(std.testing.io);
            if (ok) return;
            if (t0.durationTo(std.Io.Clock.awake.now(std.testing.io)).toNanoseconds() > ms * std.time.ns_per_ms) return error.TestDeadline;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
    }

    fn decodersLive(o: *const Log) bool {
        for (1..4) |id| if (o.tokens[id].items.len == 0) return false;
        return true;
    }

    fn allDone(o: *const Log) bool {
        return o.done == 4;
    }

    fn deinit(o: *Log) void {
        for (&o.tokens) |*t| t.deinit(std.testing.allocator);
    }
};

/// Three live decoders, then a long prompt with request cuts, served to the end; its fill ends go to `got`.
fn served(gap_ms: u32, log: *Log, got: []u32) ![]u32 {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var rig: Rig = .init(gpa);
    defer rig.target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, rig.backend(true), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 4, .prefill_step = 16, .decode_gap_ms = gap_ms });
    const prompts = [_][4]u32{ .{ 3, 1, 4, 1 }, .{ 2, 7, 1, 8 }, .{ 1, 6, 1, 8 } };
    var decoders: [3]api.Request = undefined;
    for (&decoders, &prompts) |*r, *p| r.* = .{ .prompt = p, .max_tokens = 2000, .drafts = false };
    var rows: [long_rows]u32 = undefined;
    for (&rows, 0..) |*t, i| t.* = @intCast(i % 7 + 2);
    rows[0] = long_lead;
    const cuts = [_]u32{ 1001, 1500 };
    const long: api.Request = .{ .prompt = &rows, .max_tokens = 24, .drafts = false, .chunks = &cuts };
    const e = host.engine();
    try host.start();
    {
        defer host.stop();
        for (&decoders, 1..) |*r, id| try e.submit(@intCast(id), r, .{ .ctx = log, .event = Log.event });
        try log.wait(10_000, Log.decodersLive);
        try e.submit(4, &long, .{ .ctx = log, .event = Log.event });
        try log.wait(60_000, Log.allDone);
    }
    for (rig.calls[0..rig.n]) |c| try std.testing.expectEqual(@as(u32, 0), c.cap);
    return rig.ends(long_lead, got);
}

test "decode gap: B = 3 + 1 served: the same replies, reasons and chunk ends with the gap off and on" {
    var off: Log = .{};
    defer off.deinit();
    var off_ends: [256]u32 = undefined;
    const off_got = try served(0, &off, &off_ends);
    var want: [256]u32 = undefined;
    const n = rig_file.plan(long_rows, 0, 16, &.{ 1001, 1500 }, &.{}, &want);
    try std.testing.expectEqualSlices(u32, want[0..n], off_got);
    for ([_]u32{ 1, 500, hour_ms }) |gap| {
        var on: Log = .{};
        defer on.deinit();
        var on_ends: [256]u32 = undefined;
        try std.testing.expectEqualSlices(u32, want[0..n], try served(gap, &on, &on_ends));
        for (1..5) |id| {
            try std.testing.expectEqual(@as(?api.Reason, .length), on.reasons[id]);
            try std.testing.expectEqualSlices(u32, off.tokens[id].items, on.tokens[id].items);
        }
    }
}

test "decode gap: the engine's --decode-gap milliseconds stay in the host's info, which paces its visits" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var rig: Rig = .init(gpa);
    defer rig.target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, rig.backend(true), clock.clock());
    defer core.deinit();
    for ([_]u32{ 0, 1, 500 }) |ms| {
        var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2, .prefill_step = 16, .decode_gap_ms = ms });
        defer host.stop();
        try std.testing.expectEqual(ms, host.info_.decode_gap_ms);
    }
}
