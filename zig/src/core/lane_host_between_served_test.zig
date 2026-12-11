//! TENSORFOLD_PREFILL_BETWEEN on the host's own thread: three live decoders, then a long prompt (B = 3 + 1).
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const rig_file = @import("lane_host_between_rig.zig");
const Rig = rig_file.Rig;

const long_rows = 2048;
const long_lead = 100;
const decode_tokens = 2000; // long enough that every decoder is live through the whole long prompt
const long_tokens = 24;
const cuts = [_]u32{ 1001, 1500 }; // request cuts off the 16-row grid

/// Each request's tokens and reason, and decoder token events while the long prompt fills.
const Log = struct {
    mutex: std.Io.Mutex = .init,
    tokens: [5]std.ArrayList(u32) = @splat(.empty),
    reasons: [5]?api.Reason = @splat(null),
    finishes: [5]usize = @splat(0),
    done: usize = 0,
    long_began: bool = false,
    long_open: bool = false,
    rounds_during: usize = 0,

    fn event(ctx: *anyopaque, id: api.Id, e: *const api.Event) void {
        const o: *Log = @ptrCast(@alignCast(ctx));
        o.mutex.lockUncancelable(std.testing.io);
        defer o.mutex.unlock(std.testing.io);
        switch (e.*) {
            .tokens => |t| {
                o.tokens[@intCast(id)].appendSlice(std.testing.allocator, t) catch @panic("oom");
                if (id != 4 and o.long_began and !o.long_open) o.rounds_during += 1;
            },
            .prefilled => if (id == 4) {
                o.long_open = true;
            },
            .finished => |f| {
                o.reasons[@intCast(id)] = f.reason;
                o.finishes[@intCast(id)] += 1;
                o.done += 1;
            },
            else => {},
        }
    }

    fn began(ctx: *anyopaque, s: *lanes.Stream, _: usize) void {
        const o: *Log = @ptrCast(@alignCast(ctx));
        if (s.prompt_len != long_rows) return;
        o.mutex.lockUncancelable(std.testing.io);
        defer o.mutex.unlock(std.testing.io);
        o.long_began = true;
    }

    /// Waits until `ready` holds, failing past `ms` milliseconds.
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

    fn decodersLive(o: *const Log) bool { // each decoder has committed output and none has finished
        for (1..4) |id| if (o.tokens[id].items.len == 0) return false;
        return true;
    }

    fn allDone(o: *const Log) bool {
        return o.done == 4;
    }

    fn longBegan(o: *const Log) bool {
        return o.long_began;
    }

    fn cancelledAndFailed(o: *const Log) bool {
        return o.reasons[1] != null and o.reasons[4] != null;
    }

    fn deinit(o: *Log) void {
        for (&o.tokens) |*t| t.deinit(std.testing.allocator);
    }
};

/// Three live decoders, then the long prompt, served to the end under `bound`; its fill ends go to `got`.
fn served(bound: u32, log: *Log, got: []u32) ![]u32 {
    return serve(bound, log, got, false);
}

/// `ends`: the long prompt's fourth call fails, decoder 1 is cancelled as it fills, the host stops before 2 and 3 end.
fn serve(bound: u32, log: *Log, got: []u32, comptime ends: bool) ![]u32 {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var rig: Rig = .init(gpa);
    defer rig.target.deinit();
    rig.target.prefill_hook = Log.began;
    rig.target.prefill_hook_ctx = log;
    if (ends) {
        rig.fail_lead = long_lead;
        rig.fail_call = 3;
    }
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, rig.backend(true), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 4, .prefill_step = 16 });
    host.between_rows = bound;
    const prompts = [_][4]u32{ .{ 3, 1, 4, 1 }, .{ 2, 7, 1, 8 }, .{ 1, 6, 1, 8 } };
    var decoders: [3]api.Request = undefined;
    const tokens: u32 = if (ends) 1 << 20 else decode_tokens; // ends: still decoding when the host stops
    for (&decoders, &prompts) |*r, *p| r.* = .{ .prompt = p, .max_tokens = tokens, .drafts = false };
    var rows: [long_rows]u32 = undefined;
    for (&rows, 0..) |*t, i| t.* = @intCast(i % 7 + 2);
    rows[0] = long_lead;
    const long: api.Request = .{ .prompt = &rows, .max_tokens = long_tokens, .drafts = false, .chunks = &cuts };
    const e = host.engine();
    try host.start();
    {
        defer host.stop();
        for (&decoders, 1..) |*r, id| try e.submit(@intCast(id), r, .{ .ctx = log, .event = Log.event });
        try log.wait(10_000, Log.decodersLive);
        log.mutex.lockUncancelable(std.testing.io);
        const live = log.done == 0;
        log.mutex.unlock(std.testing.io);
        if (!live) return error.DecoderEndedBeforeTheLongPrompt;
        try e.submit(4, &long, .{ .ctx = log, .event = Log.event });
        if (ends) {
            try log.wait(10_000, Log.longBegan);
            e.cancel(1);
            try log.wait(10_000, Log.cancelledAndFailed);
        } else try log.wait(60_000, Log.allDone);
    }
    for (rig.calls[0..rig.n]) |c| try std.testing.expectEqual(@as(u32, 0), c.cap); // max_rows as passed
    return rig.ends(long_lead, got);
}

test "prefill between: B = 3 + 1 served: the same replies, reasons and fill ends on and off; fewer rounds wait" {
    var off: Log = .{};
    defer off.deinit();
    var off_ends: [256]u32 = undefined;
    const off_got = try served(0, &off, &off_ends);
    var want: [256]u32 = undefined;
    const n = rig_file.plan(long_rows, 0, 16, &cuts, &.{}, &want);
    try std.testing.expectEqualSlices(u32, want[0..n], off_got);
    for ([_]u32{ 64, 256 }) |bound| {
        var on: Log = .{};
        defer on.deinit();
        var on_ends: [256]u32 = undefined;
        try std.testing.expectEqualSlices(u32, want[0..n], try served(bound, &on, &on_ends));
        for (1..5) |id| {
            try std.testing.expectEqual(@as(?api.Reason, .length), on.reasons[id]);
            try std.testing.expectEqual(@as(?api.Reason, .length), off.reasons[id]);
            try std.testing.expectEqual(@as(usize, if (id == 4) long_tokens else decode_tokens), on.tokens[id].items.len);
            try std.testing.expectEqualSlices(u32, off.tokens[id].items, on.tokens[id].items);
        }
        try std.testing.expect(on.long_open and off.long_open);
        try std.testing.expect(on.rounds_during < off.rounds_during); // whole chunks a visit, not one
    }
}

test "prefill between: B = 3 + 1 served: a failure, a cancel and the host's stop end each request once, on and off" {
    for ([_]u32{ 0, 64 }) |bound| {
        var log: Log = .{};
        defer log.deinit();
        var got: [256]u32 = undefined;
        const fills = try serve(bound, &log, &got, true);
        try std.testing.expectEqual(@as(usize, 3), fills.len); // three whole chunks, then the failing fourth call
        try std.testing.expectEqual(@as(?api.Reason, .cancelled), log.reasons[1]);
        try std.testing.expectEqual(@as(?api.Reason, .failed), log.reasons[4]);
        for (1..5) |id| try std.testing.expectEqual(@as(usize, 1), log.finishes[id]);
        for (2..4) |id| try std.testing.expectEqual(@as(?api.Reason, .cancelled), log.reasons[id]); // by the stop
        try std.testing.expect(!log.long_open);
    }
}
