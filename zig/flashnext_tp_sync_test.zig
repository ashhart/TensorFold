//! The production host seam with a recording command queue and transport, without Metal or RDMA.
const std = @import("std");
const t = std.testing;
const Job = @import("src/families/flashnext/tp_job.zig").Job;
const Step = enum { end, retain, commit, release, relay, flush, peer, signal, buffer, wait, encoder };
var steps: [64]Step = undefined;
var n: usize = 0;
var now_ns: u64 = 0;
var jump: u64 = 1;
var bad_clock = false;
var gpu_state: enum { pending, done, failed } = .done;
var signaled: u64 = 0;
var now_step: u64 = 0;
var sleeps: usize = 0;
var ready_at: ?u64 = null;
var publish_at: ?u64 = null;
var publish_word: ?*u64 = null;
var cancel_at: ?u64 = null;
var cancel_word: ?*std.atomic.Value(bool) = null;
fn note(s: Step) void {
    steps[n] = s;
    n += 1;
}
fn publishReady() void {
    if (publish_at) |at| if (now_ns >= at) {
        @atomicStore(u64, publish_word.?, 1, .release);
    };
    if (cancel_at) |at| if (now_ns >= at) {
        cancel_word.?.store(true, .release);
    };
}
const Clock = struct {
    pub fn now() !u64 {
        if (bad_clock) return error.ClockUnavailable;
        const out = now_ns;
        now_ns +%= now_step;
        publishReady();
        return out;
    }
    pub fn pause(_: u64) void {
        sleeps += 1;
        now_ns +%= jump;
        publishReady();
    }
};
const Metal = struct {
    pub const DispatchType = enum { serial, concurrent };
    pub const SharedEvent = struct {
        pub fn set(_: @This(), value: u64) void {
            signaled = value;
            note(.signal);
        }
    };
    pub const CommandBuffer = struct {
        pub fn retain(s: @This()) @This() {
            note(.retain);
            return s;
        }
        pub fn release(_: @This()) void {
            note(.release);
        }
        pub fn commit(_: @This()) void {
            note(.commit);
        }
        pub fn status(_: @This()) enum { committed, completed, @"error" } {
            if (ready_at) |at| if (now_ns >= at) return .completed;
            return switch (gpu_state) {
                .pending => .committed,
                .done => .completed,
                .failed => .@"error",
            };
        }
        pub fn gpuTimes(_: @This()) ?[2]f64 {
            return .{ 1, 2 };
        }
        pub fn waitFor(_: @This(), _: SharedEvent, value: u64) void {
            std.debug.assert(signaled == value and value != 0);
            note(.wait);
        }
        pub fn compute(_: @This(), _: DispatchType) ComputeEncoder {
            note(.encoder);
            return .{};
        }
    };
    pub const ComputeEncoder = struct {
        pub fn end(_: @This()) void {
            note(.end);
        }
        pub fn commandBuffer(_: @This()) CommandBuffer {
            return .{};
        }
        pub fn dispatchType(_: @This()) DispatchType {
            return .serial;
        }
    };
    pub const Queue = struct {
        pub fn commandBuffer(_: @This()) CommandBuffer {
            note(.buffer);
            return .{};
        }
    };
};
const Sync = @import("src/families/flashnext/tp_sync.zig").Session(Metal, Clock);
const seam = @import("src/families/flashnext/tp_sync_exchange.zig");
const Fake = struct {
    pub const failure_default = error.TpPeerFailed;
    pub const silent_error = error.TpPeerSilent;
    pub const down_error = error.TpPeerDown;
    failure_code: std.atomic.Value(u32) = .init(0),
    peer_probe: ?@import("src/core/peer_failure.zig").Probe = null,

    stats: bool = false,
    rank: u32 = 0,
    sync: Sync = .{ .event = .{}, .active = true },
    sync_queue: ?Metal.Queue = .{},
    failed: std.atomic.Value(bool) = .init(false),
    rd: struct {
        pub fn flush(_: @This()) !void {
            note(.flush);
        }
    } = .{},
    missing: bool = false,
    stopped: bool = false,
    send_failed: bool = false,
    sent: ?u8 = null,
    pub fn relay(f: *@This(), job: Job) !void {
        note(.relay);
        if (f.send_failed) return error.PeerDown;
        f.sent = @intCast(job.value);
    }
    pub fn hostWait(f: *@This(), _: usize, _: u64) !void {
        note(.peer);
        if (f.stopped) return error.TpStopping;
        if (f.missing) return error.TpPeerSilent;
    }
};
fn reset() void {
    n = 0;
    now_ns = 0;
    jump = 1;
    bad_clock = false;
    gpu_state = .done;
    signaled = 0;
    now_step = 0;
    sleeps = 0;
    ready_at = null;
    publish_at = null;
    publish_word = null;
    cancel_at = null;
    cancel_word = null;
}

test "TP host sync: producer completion, transport flush and peer acquire precede the event and consumer" {
    reset();
    var f: Fake = .{};
    var enc: Metal.ComputeEncoder = .{};
    try seam.cut(&f, &enc, @as(?Job, .{ .value = 3 }), 8, 0xffff_ffff);
    try t.expectEqualSlices(Step, &.{ .end, .retain, .commit, .release, .relay, .flush, .peer, .signal, .buffer, .wait, .encoder }, steps[0..n]);
    try t.expectEqual(@as(?u8, 3), f.sent);
    try t.expect(f.sync.active and !f.sync.abandoned);
    try t.expectEqual(@as(u64, 1), f.sync.ticket);
    try seam.cut(&f, &enc, @as(?Job, null), 8, 0);
    try t.expectEqual(@as(u64, 2), f.sync.ticket);
}

test "TP host sync: a missing peer or shutdown never signals or creates a consumer" {
    for ([_]bool{ false, true }) |stop| {
        reset();
        var f: Fake = .{ .missing = !stop, .stopped = stop };
        var enc: Metal.ComputeEncoder = .{};
        const err = if (stop) error.TpStopping else error.TpPeerSilent;
        try t.expectError(err, seam.cut(&f, &enc, @as(?Job, .{ .value = 1 }), 8, 7));
        try t.expectEqual(@as(u64, 0), signaled);
        try t.expect(!f.sync.active and !f.sync.abandoned and f.failed.load(.acquire));
        const count = n;
        try t.expectError(err, seam.cut(&f, &enc, @as(?Job, .{ .value = 2 }), 8, 8));
        try t.expectEqual(count, n);
    }
}

test "TP host sync: timed out producers retain backing and prevent every later submission" {
    reset();
    gpu_state = .pending;
    jump = Sync.timeout_ns;
    var f: Fake = .{};
    var enc: Metal.ComputeEncoder = .{};
    try t.expectError(error.TpGpuTimeout, seam.cut(&f, &enc, @as(?Job, .{ .value = 1 }), 8, 7));
    try t.expectEqualSlices(Step, &.{ .end, .retain, .commit }, steps[0..n]);
    try t.expect(f.sync.abandoned and !f.sync.active);
    try t.expectEqual(@as(u64, 0), signaled);
    try t.expectError(error.TpGpuTimeout, f.sync.submit(.{}));
    try t.expectEqual(@as(usize, 3), n);
}

test "TP host sync: a completed GPU error releases its handle but refuses publication" {
    reset();
    gpu_state = .failed;
    var f: Fake = .{};
    var enc: Metal.ComputeEncoder = .{};
    try t.expectError(error.TpGpuFailed, seam.cut(&f, &enc, @as(?Job, .{ .value = 1 }), 8, 7));
    try t.expectEqualSlices(Step, &.{ .end, .retain, .commit, .release }, steps[0..n]);
    try t.expect(!f.sync.abandoned and !f.sync.active);
}

test "TP host sync: failed transport retains its registered source and never publishes" {
    reset();
    var f: Fake = .{ .send_failed = true };
    var enc: Metal.ComputeEncoder = .{};
    try t.expectError(error.PeerDown, seam.cut(&f, &enc, @as(?Job, .{ .value = 1 }), 8, 7));
    try t.expect(f.sync.abandoned);
    try t.expectEqual(@as(u64, 0), signaled);
}

test "TP host sync: failed, backwards and frozen clocks cannot leave an unbounded producer wait" {
    for (0..3) |which| {
        reset();
        gpu_state = .pending;
        if (which == 0) bad_clock = true;
        if (which == 1) {
            now_ns = 100;
            jump = std.math.maxInt(u64) - 49;
        }
        if (which == 2) jump = 0;
        var s: Sync = .{};
        const err = switch (which) {
            0 => error.ClockUnavailable,
            1 => error.TpClockFailed,
            else => error.TpGpuTimeout,
        };
        try t.expectError(err, s.submit(.{}));
        try t.expect(s.abandoned);
        try t.expectEqualSlices(Step, &.{ .retain, .commit }, steps[0..n]);
    }
}

test "TP host sync: the shared event counter never wraps or opens a consumer after exhaustion" {
    reset();
    var s: Sync = .{ .event = .{}, .ticket = std.math.maxInt(u64) };
    try t.expectError(error.TpEventExhausted, s.resumeAfterPublication(.{}, .concurrent));
    try t.expectEqual(@as(usize, 0), n);
}

test "TP host sync: real acquire wait refuses frozen clocks and cancellation at an already arrived flag" {
    const waiter = @import("src/families/flashnext/tp_host_wait.zig");
    reset();
    jump = 0;
    var failed: std.atomic.Value(bool) = .init(false);
    var stop: std.atomic.Value(bool) = .init(false);
    var quitting: std.atomic.Value(bool) = .init(false);
    const state: waiter.State = .{ .failed = &failed, .stop = &stop, .quitting = &quitting };
    var flag: u64 = 0;
    try t.expectError(error.TpPeerSilent, waiter.waitWith(Clock, &flag, 1, state, 100_000));
    flag = 1;
    stop.store(true, .release);
    try t.expectError(error.TpStopping, waiter.waitWith(Clock, &flag, 1, state, 100_000));
}

test {
    _ = @import("src/families/flashnext/tp_host_wait.zig");
}

const Objects = struct {
    pub fn drainUsing(_: @This(), waiter: anytype) !void {
        try waiter.submit(.{});
    }
};

test "TP host sync: teardown drains all owners and the main queue, then flushes once before release is allowed" {
    reset();
    var f: Fake = .{};
    f.sync.failure = error.TpPeerSilent;
    try t.expect(seam.prepareDrop(&f, Objects{}, Metal.Queue{}));
    try t.expectEqualSlices(Step, &.{ .retain, .commit, .release, .buffer, .retain, .commit, .release, .flush }, steps[0..n]);
    const count = n;
    try t.expect(seam.prepareDrop(&f, Objects{}, Metal.Queue{}));
    try t.expectEqual(count, n);
}

test "TP host sync: incomplete teardown retains every owner and never starts a second drain" {
    reset();
    gpu_state = .pending;
    jump = Sync.timeout_ns;
    var f: Fake = .{};
    try t.expect(!seam.prepareDrop(&f, Objects{}, Metal.Queue{}));
    try t.expect(f.sync.abandoned);
    try t.expectEqualSlices(Step, &.{ .retain, .commit }, steps[0..n]);
    try t.expect(!seam.prepareDrop(&f, Objects{}, Metal.Queue{}));
    try t.expectEqual(@as(usize, 2), n);
}

test {
    _ = @import("src/families/flashnext/tp_seq.zig");
}

test "TP host sync: the pair kernel's arithmetic bytes, and a row's argmax on integer bf16 keys (#11478)" {
    const source = @import("src/families/flashnext/tp_source.zig");
    const s = source.source;
    const a = std.mem.indexOf(u8, s, "inline void tp_post_poll(").?;
    const b = std.mem.indexOfPos(u8, s, a, "// a row's argmax").?;
    const c = std.mem.indexOfPos(u8, s, b, "// one thread polls").?;
    const d = std.mem.indexOfPos(u8, s, c, "// a stream update").?;
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    hash.update(s[0..a]);
    hash.update(s[b..c]);
    hash.update(s[d..]);
    var got: [32]u8 = undefined;
    hash.final(&got);
    var bytes: [32]u8 = undefined;
    // re-pinned for #11478: the argmax keys bf16 words as integers (core/pair.metal reads fp32 logits)
    const expected = std.fmt.hexToBytes(&bytes, "ad29bc6c7453d5a28e739370409c978b64430697cd4f0e7954b5e1c215a0c839") catch unreachable;
    try t.expectEqualSlices(u8, expected, &got);
    const pick = s[b..c];
    try t.expect(std.mem.indexOf(u8, pick, "(u & 0x8000u) ? (0x10000u - u) : (u ^ 0x8000u)") != null);
    try t.expect(std.mem.indexOf(u8, pick, "float(") == null and std.mem.indexOf(u8, pick, "(vp == vm && ap < am)") != null);
    try t.expectEqualStrings("#define TF_TP_HOST_SYNC 1\n" ++ source.source, source.host_source);
}

test "TP host sync: an enabled rank requires the same peer mode, while the default retains old-peer compatibility" {
    const Peer = struct {
        peer: u32 = 1,
        win: []u8,
        waited: bool = false,
        rd: struct {
            pub fn signal(_: @This(), _: u32, _: usize, _: u64) !void {}
        } = .{},
        pub fn hostWait(p: *@This(), _: usize, _: u64) !void {
            p.waited = true;
            if (@as(*const u64, @ptrCast(@alignCast(p.win.ptr))).* == 0) return error.TpPeerSilent;
        }
    };
    for ([_]u64{ 0, 1, 2 }) |mode| {
        var word = mode;
        var peer: Peer = .{ .win = std.mem.asBytes(&word) };
        if (mode == 2) try seam.negotiate(&peer, 0, true) else try t.expectError(if (mode == 0) error.TpPeerSilent else error.TpSyncModeMismatch, seam.negotiate(&peer, 0, true));
        try t.expect(peer.waited);
        peer.waited = false;
        if (mode == 2) try t.expectError(error.TpSyncModeMismatch, seam.negotiate(&peer, 0, false)) else try seam.negotiate(&peer, 0, false);
        try t.expect(!peer.waited);
    }
}

test "TP host sync: prefix GPU durations are consumed once across prompt and decode boundaries" {
    reset();
    var s: Sync = .{};
    try s.submit(.{});
    try s.submit(.{});
    try t.expectEqual(@as(f64, 2), s.takeSeconds());
    try t.expectEqual(@as(f64, 0), s.takeSeconds());
}

test "TP host sync: a short real producer wait completes without a sleep quantum" {
    reset();
    now_step = 1000;
    jump = 50_000;
    gpu_state = .pending;
    ready_at = 20_000;
    var s: Sync = .{};
    try s.submit(.{});
    try t.expectEqual(@as(usize, 0), sleeps);
    try t.expect(now_ns >= 20_000 and now_ns < 30_000);
    try t.expect(!s.abandoned);
    try t.expectEqualSlices(Step, &.{ .retain, .commit, .release }, steps[0..n]);
}

test "TP host sync: a long producer wait yields after the bounded spin" {
    reset();
    now_step = 1000;
    jump = 50_000;
    gpu_state = .pending;
    ready_at = 250_000;
    var s: Sync = .{};
    try s.submit(.{});
    try t.expect(sleeps > 0 and sleeps <= 4);
    try t.expect(now_ns >= 250_000 and now_ns < 305_000);
    try t.expect(!s.abandoned);
}

test "TP host sync: actual peer acquire catches a short arrival without sleeping and still times out" {
    const waiter = @import("src/families/flashnext/tp_host_wait.zig");
    var failed: std.atomic.Value(bool) = .init(false);
    var stop: std.atomic.Value(bool) = .init(false);
    var quitting: std.atomic.Value(bool) = .init(false);
    const state: waiter.State = .{ .failed = &failed, .stop = &stop, .quitting = &quitting };
    reset();
    now_step = 1000;
    jump = 50_000;
    var flag: u64 = 0;
    publish_word = &flag;
    publish_at = 20_000;
    try waiter.waitWith(Clock, &flag, 1, state, 100_000);
    try t.expectEqual(@as(usize, 0), sleeps);
    try t.expect(now_ns >= 20_000 and now_ns < 30_000);
    try t.expectEqual(@as(u64, 1), flag);
    reset();
    now_step = 1000;
    flag = 0;
    try t.expectError(error.TpPeerSilent, waiter.waitWith(Clock, &flag, 1, state, 10_000));
    try t.expectEqual(@as(usize, 0), sleeps);
    try t.expect(now_ns <= 12_000);
}

test "TP host sync: cancellation and failure during spinning refuse even an arriving peer flag" {
    const waiter = @import("src/families/flashnext/tp_host_wait.zig");
    for (0..3) |which| {
        var failed: std.atomic.Value(bool) = .init(false);
        var stop: std.atomic.Value(bool) = .init(false);
        var quitting: std.atomic.Value(bool) = .init(false);
        const state: waiter.State = .{ .failed = &failed, .stop = &stop, .quitting = &quitting };
        reset();
        now_step = 1000;
        var flag: u64 = 0;
        publish_word = &flag;
        publish_at = 20_000;
        cancel_word = switch (which) {
            0 => &failed,
            1 => &stop,
            else => &quitting,
        };
        cancel_at = 20_000;
        try t.expectError(if (which == 0) error.TpPeerFailed else error.TpStopping, waiter.waitWith(Clock, &flag, 1, state, 100_000));
        try t.expectEqual(@as(usize, 0), sleeps);
    }
}

test "TP host sync: a frozen clock exhausts the finite spin count and then sleeps" {
    const poll = @import("src/families/flashnext/tp_poll.zig");
    reset();
    var backoff: poll.Backoff = .{};
    for (0..poll.spin_polls) |_| backoff.pause(Clock, 0);
    try t.expectEqual(@as(usize, 0), sleeps);
    backoff.pause(Clock, 0);
    try t.expectEqual(@as(usize, 1), sleeps);
    reset();
    backoff = .{};
    backoff.pause(Clock, poll.spin_ns);
    try t.expectEqual(@as(usize, 1), sleeps);
}

test "TP host sync: optional successful-stage timings do not change recorded exchange order" {
    reset();
    now_step = 1;
    var f: Fake = .{ .stats = true };
    var enc: Metal.ComputeEncoder = .{};
    try seam.cut(&f, &enc, @as(?Job, .{ .kind = .reduce, .value = 3 }), 8, 1);
    try t.expectEqualSlices(Step, &.{ .end, .retain, .commit, .release, .relay, .flush, .peer, .signal, .buffer, .wait, .encoder }, steps[0..n]);
    try t.expectEqual(@as(u64, 1), f.sync.metrics.calls);
    const b = f.sync.metrics.kinds[@backingInt(@import("src/families/flashnext/tp_sync_stats.zig").Kind.reduce)];
    try t.expectEqual(@as(u64, 1), b.calls);
    try t.expectEqualSlices(u64, &.{ 2, 1, 1, 1 }, &b.ns);
    try t.expectEqual(@as(u64, 5), b.max_ns);
    reset();
    f = .{};
    try seam.cut(&f, &enc, @as(?Job, .{ .value = 3 }), 8, 1);
    try t.expectEqual(@as(u64, 0), f.sync.metrics.calls);
}
