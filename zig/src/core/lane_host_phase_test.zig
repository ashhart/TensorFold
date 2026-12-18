//! Per-phase request gauges in LaneHost and load_ledger: idle, transition, concurrency, cancel, error and requeue.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const Ledger = api.load_ledger.Ledger;
const Reason = api.Reason;
const Id = api.Id;
const Event = api.Event;
const Request = api.Request;

const Box = struct {
    mutex: std.Io.Mutex = .init,
    prefilled: usize = 0,
    done: ?Reason = null,

    fn event(ctx: *anyopaque, _: Id, e: *const Event) void {
        const b: *@This() = @ptrCast(@alignCast(ctx));
        b.mutex.lockUncancelable(std.testing.io);
        defer b.mutex.unlock(std.testing.io);
        switch (e.*) {
            .prefilled => b.prefilled += 1,
            .finished => |f| b.done = f.reason,
            else => {},
        }
    }

    fn waitPrefilled(b: *@This()) void {
        while (true) {
            b.mutex.lockUncancelable(std.testing.io);
            const seen = b.prefilled > 0 or b.done != null;
            b.mutex.unlock(std.testing.io);
            if (seen) return;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
    }

    fn wait(b: *@This()) Reason {
        while (true) {
            b.mutex.lockUncancelable(std.testing.io);
            const d = b.done;
            b.mutex.unlock(std.testing.io);
            if (d) |r| return r;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
    }

    fn sink(b: *@This()) api.Sink {
        return .{ .ctx = b, .event = event };
    }
};

const hold_word: u32 = 11;
const pause_word: u32 = 22;
const hold_and_pause_word: u32 = 33;

const HookState = struct {
    hold_entered: std.atomic.Value(bool) = .init(false),
    hold_release: std.atomic.Value(bool) = .init(false),
    paused_streams: [4]?*lanes.Stream = @splat(null),
    paused_count: std.atomic.Value(usize) = .init(0),

    fn hook(ctx: *anyopaque, s: *lanes.Stream, chunk: usize) void {
        const st: *@This() = @ptrCast(@alignCast(ctx));
        if (chunk != 0) return;
        const first = s.prompt()[0];
        if (first == pause_word or first == hold_and_pause_word) {
            s.paused = true;
            const slot = st.paused_count.fetchAdd(1, .acq_rel);
            if (slot < st.paused_streams.len) st.paused_streams[slot] = s;
        }
        if (first == hold_word or first == hold_and_pause_word) {
            st.hold_entered.store(true, .release);
            while (!st.hold_release.load(.acquire)) {
                std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
            }
        }
    }

    fn waitHoldEntered(st: *@This()) void {
        while (!st.hold_entered.load(.acquire)) {
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
    }

    fn unpauseAll(st: *@This(), host: *LaneHost) void {
        host.lock();
        const n = @min(st.paused_count.load(.acquire), st.paused_streams.len);
        for (st.paused_streams[0..n]) |maybe| {
            if (maybe) |s| s.paused = false;
        }
        host.wake.signal(host.io);
        host.unlock();
    }
};

const Rig = struct {
    cfg: lanes.Config,
    target: lanes.fake.Fake,
    clock: lanes.fake.FixedClock = .{},
    core: lanes.Engine = undefined,
    host: LaneHost = undefined,
    hook_state: HookState = .{},

    fn init(r: *Rig, info: api.Info) !void {
        const gpa = std.testing.allocator;
        r.cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .hidden_rows = true }, 8, 7);
        r.target = .{ .gpa = gpa, .prefill_chunks = 2 };
        r.clock = .{};
        r.hook_state = .{};
        r.target.prefill_hook = HookState.hook;
        r.target.prefill_hook_ctx = &r.hook_state;
        r.core = lanes.Engine.init(gpa, &r.cfg, r.target.backend(), r.clock.clock());
        r.host = LaneHost.init(gpa, std.testing.io, &r.core, info);
    }

    fn deinit(r: *Rig) void {
        r.host.stop();
        r.core.deinit();
        r.target.deinit();
        r.cfg.deinit(std.testing.allocator);
    }

    fn expectPhases(r: *Rig, ledger: *Ledger, running: u32, prefilling: u32, decoding: u32, waiting: u32) !void {
        const req = ledger.read().requests.?;
        try std.testing.expectEqual(running, req.running);
        try std.testing.expectEqual(@as(?u32, prefilling), req.prefilling);
        try std.testing.expectEqual(@as(?u32, decoding), req.decoding);
        try std.testing.expectEqual(running, req.prefilling.? + req.decoding.?);
        try std.testing.expectEqual(waiting, req.waiting);
        var st: api.Status = .{};
        r.host.engine().status(&st, &.{});
        try std.testing.expectEqual(running, st.running);
        try std.testing.expectEqual(@as(?u32, prefilling), st.prefilling);
        try std.testing.expectEqual(@as(?u32, decoding), st.decoding);
        try std.testing.expectEqual(running, st.prefilling.? + st.decoding.?);
        try std.testing.expectEqual(waiting, st.waiting);
    }

    fn waitCounts(ledger: *Ledger, running: u32, prefilling: u32, decoding: u32, waiting: u32) !void {
        var tries: usize = 0;
        while (tries < 2000) : (tries += 1) {
            if (ledger.read().requests) |req| {
                if (req.running == running and req.prefilling == prefilling and req.decoding == decoding and req.waiting == waiting) return;
            }
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
        return error.PhaseWaitTimeout;
    }
};

test "per-phase gauges: idle, single-request prefill-to-decode transition, and completion" {
    var rig: Rig = undefined;
    try rig.init(.{ .lanes = 2 });
    defer rig.deinit();
    var ledger: Ledger = .init(std.testing.io);
    ledger.attach(rig.host.engine());
    defer ledger.detach(false);
    try rig.expectPhases(&ledger, 0, 0, 0, 0);
    try rig.host.start();
    const prompt = [_]u32{ hold_and_pause_word, 2, 7, 1 };
    const req: Request = .{ .prompt = &prompt, .max_tokens = 4 };
    var box: Box = .{};
    try rig.host.engine().submit(1, &req, box.sink());
    rig.hook_state.waitHoldEntered();
    try rig.expectPhases(&ledger, 1, 1, 0, 0);
    rig.hook_state.hold_release.store(true, .release);
    box.waitPrefilled();
    try Rig.waitCounts(&ledger, 1, 0, 1, 0);
    try rig.expectPhases(&ledger, 1, 0, 1, 0);
    rig.hook_state.unpauseAll(&rig.host);
    try std.testing.expectEqual(Reason.length, box.wait());
    try Rig.waitCounts(&ledger, 0, 0, 0, 0);
    try rig.expectPhases(&ledger, 0, 0, 0, 0);
}

test "per-phase gauges: concurrent mixed prefill and decode with queued waiter" {
    var rig: Rig = undefined;
    try rig.init(.{ .lanes = 2 });
    defer rig.deinit();
    var ledger: Ledger = .init(std.testing.io);
    ledger.attach(rig.host.engine());
    defer ledger.detach(false);
    try rig.host.start();
    const p1 = [_]u32{ pause_word, 3, 4, 5 };
    const p2 = [_]u32{ hold_and_pause_word, 6, 7, 8 };
    const p3 = [_]u32{ 1, 2, 3, 4 };
    const r1: Request = .{ .prompt = &p1, .max_tokens = 4 };
    const r2: Request = .{ .prompt = &p2, .max_tokens = 4 };
    const r3: Request = .{ .prompt = &p3, .max_tokens = 4 };
    var b1: Box = .{};
    var b2: Box = .{};
    var b3: Box = .{};
    try rig.host.engine().submit(1, &r1, b1.sink());
    b1.waitPrefilled();
    try Rig.waitCounts(&ledger, 1, 0, 1, 0);
    try rig.host.engine().submit(2, &r2, b2.sink());
    rig.hook_state.waitHoldEntered();
    try rig.host.engine().submit(3, &r3, b3.sink());
    try Rig.waitCounts(&ledger, 2, 1, 1, 1);
    try rig.expectPhases(&ledger, 2, 1, 1, 1);
    rig.hook_state.hold_release.store(true, .release);
    b2.waitPrefilled();
    try Rig.waitCounts(&ledger, 2, 0, 2, 1);
    try rig.expectPhases(&ledger, 2, 0, 2, 1);
    rig.hook_state.unpauseAll(&rig.host);
    try std.testing.expectEqual(Reason.length, b1.wait());
    try std.testing.expectEqual(Reason.length, b2.wait());
    try std.testing.expectEqual(Reason.length, b3.wait());
    try Rig.waitCounts(&ledger, 0, 0, 0, 0);
    try rig.expectPhases(&ledger, 0, 0, 0, 0);
}

test "per-phase gauges: cancellation during prefill and decode leaves zero gauge leak" {
    var rig: Rig = undefined;
    try rig.init(.{ .lanes = 2 });
    defer rig.deinit();
    var ledger: Ledger = .init(std.testing.io);
    ledger.attach(rig.host.engine());
    defer ledger.detach(false);
    try rig.host.start();
    const p1 = [_]u32{ hold_word, 2, 3, 4 };
    const r1: Request = .{ .prompt = &p1, .max_tokens = 4 };
    var b1: Box = .{};
    try rig.host.engine().submit(1, &r1, b1.sink());
    rig.hook_state.waitHoldEntered();
    try rig.expectPhases(&ledger, 1, 1, 0, 0);
    rig.host.engine().cancel(1);
    rig.hook_state.hold_release.store(true, .release);
    try std.testing.expectEqual(Reason.cancelled, b1.wait());
    try Rig.waitCounts(&ledger, 0, 0, 0, 0);
    const p2 = [_]u32{ pause_word, 5, 6, 7 };
    const r2: Request = .{ .prompt = &p2, .max_tokens = 8 };
    var b2: Box = .{};
    try rig.host.engine().submit(2, &r2, b2.sink());
    b2.waitPrefilled();
    try Rig.waitCounts(&ledger, 1, 0, 1, 0);
    rig.host.engine().cancel(2);
    try std.testing.expectEqual(Reason.cancelled, b2.wait());
    try Rig.waitCounts(&ledger, 0, 0, 0, 0);
    try rig.expectPhases(&ledger, 0, 0, 0, 0);
}

test "per-phase gauges: prefill error, decode round error and requeue leave zero gauge leak" {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = log_level;
    var rig: Rig = undefined;
    try rig.init(.{ .lanes = 2 });
    defer rig.deinit();
    var ledger: Ledger = .init(std.testing.io);
    ledger.attach(rig.host.engine());
    defer ledger.detach(false);
    rig.target.refuse_sampled = true;
    try rig.host.start();
    const p1 = [_]u32{ 1, 2, 3, 4 };
    const r_err: Request = .{ .prompt = &p1, .max_tokens = 4, .sampling = .{ .temperature = 0.7, .seed = 1 } };
    var b_err: Box = .{};
    try rig.host.engine().submit(1, &r_err, b_err.sink());
    try std.testing.expectEqual(Reason.failed, b_err.wait());
    try Rig.waitCounts(&ledger, 0, 0, 0, 0);
    rig.target.refuse_sampled = false;
    rig.target.fail_round = 1;
    const r_round: Request = .{ .prompt = &p1, .max_tokens = 6 };
    var b_round: Box = .{};
    try rig.host.engine().submit(2, &r_round, b_round.sink());
    try std.testing.expectEqual(Reason.failed, b_round.wait());
    try Rig.waitCounts(&ledger, 0, 0, 0, 0);
    rig.target.fail_round = null;
    rig.target.memory_lanes = 1;
    const p_hold = [_]u32{ pause_word, 2, 7, 1 };
    const r_hold: Request = .{ .prompt = &p_hold, .max_tokens = 4 };
    const r_wait: Request = .{ .prompt = &p1, .max_tokens = 4 };
    var b_hold: Box = .{};
    var b_wait: Box = .{};
    try rig.host.engine().submit(3, &r_hold, b_hold.sink());
    b_hold.waitPrefilled();
    try Rig.waitCounts(&ledger, 1, 0, 1, 0);
    try rig.host.engine().submit(4, &r_wait, b_wait.sink());
    while (ledger.read().requests.?.requeued == 0) {
        std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    }
    try Rig.waitCounts(&ledger, 1, 0, 1, 1);
    rig.hook_state.unpauseAll(&rig.host);
    try std.testing.expectEqual(Reason.length, b_hold.wait());
    try std.testing.expectEqual(Reason.length, b_wait.wait());
    try Rig.waitCounts(&ledger, 0, 0, 0, 0);
}

test "per-phase gauges: warm prompt-only pass stays prefilling and never counts as decoding" {
    var rig: Rig = undefined;
    try rig.init(.{ .lanes = 1, .warm_turns = true });
    defer rig.deinit();
    var ledger: Ledger = .init(std.testing.io);
    ledger.attach(rig.host.engine());
    defer ledger.detach(false);
    try rig.host.start();
    const p = [_]u32{ hold_word, 2, 3, 4 };
    const r: Request = .{ .prompt = &p, .max_tokens = 0, .background = true };
    var b: Box = .{};
    try rig.host.engine().submit(1, &r, b.sink());
    rig.hook_state.waitHoldEntered();
    try rig.expectPhases(&ledger, 1, 1, 0, 0);
    rig.hook_state.hold_release.store(true, .release);
    try std.testing.expectEqual(Reason.length, b.wait());
    try Rig.waitCounts(&ledger, 0, 0, 0, 0);
}
