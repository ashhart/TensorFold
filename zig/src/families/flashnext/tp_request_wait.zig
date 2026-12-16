//! The pair's waits outside a handoff: rank 1's idle wait, rank 0's request ack and the step both ranks take.
const std = @import("std");
const host_wait = @import("tp_host_wait.zig");
const poll = @import("tp_poll.zig");
const words = @import("fabric").words;
const failure = @import("../../core/peer_failure.zig");
pub const Request = struct { head: *const [64]u8, tokens: [*]const u32 };
pub const Clock = struct {
    pub const now = words.checkedNowNs;
    pub const pause = words.pause;
};
pub fn waiting(t: anytype, flag: usize) bool {
    failure.check(t) catch return true; // rank 1 readying a buffer between requests: no decode path
    return t.quitting.load(.acquire) or @atomicLoad(u64, word(t, flag), .acquire) > t.req;
}
pub fn wait(t: anytype, flag: usize, data: usize) !?Request {
    return waitWith(Clock, t, flag, data);
}
/// Rank 1 between requests: idle for the pair's liveness beat until rank 0's next request is here.
pub fn waitWith(comptime C: type, t: anytype, flag: usize, data: usize) !?Request {
    t.live.idle();
    t.req += 1;
    const first: poll.Backoff = if (napping(t)) poll.Backoff.napping(.{}) else .{};
    if (t.sync.event != null) {
        host_wait.waitBacked(word(t, flag), t.req, failure.state(t, host_wait.State), 300 * std.time.ns_per_s, first) catch |err| {
            if (err == error.TpStopping) return null;
            t.sync.failure = err;
            failure.note(t, err);
            return err;
        };
    } else if (try until(C, t, word(t, flag), .request, first, null) == null) return null;
    t.live.busy();
    return .{ .head = @ptrCast(t.win.ptr + data), .tokens = @ptrCast(@alignCast(t.win.ptr + data + 64)) };
}

/// Rank 0's wait for rank 1's answer: 300 s, since rank 1 may still be loading.
pub fn ack(t: anytype, flag: usize) !bool {
    return ackWith(Clock, t, flag, 300 * std.time.ns_per_s);
}

/// Polls briefly, then sleeps between polls, as the short host handoffs do; a peer-down notice ends it by name.
pub fn ackWith(comptime C: type, t: anytype, flag: usize, timeout_ns: u64) !bool {
    const v = (try until(C, t, word(t, flag), .ack, if (napping(t)) poll.Backoff.napping(.{}) else .{}, timeout_ns)).?;
    return v >> 1 == t.req and v & 1 != 0;
}

/// Rank 1's wait for rank 0's decision at a step both take: 10 s.
pub fn control(t: anytype, flag: usize) !u64 {
    return controlWith(Clock, t, flag, 10 * std.time.ns_per_s);
}

/// It runs at every step, so it spins through a normal step's skew (TF_FLASHNEXT_TP_HOST_NAP=1: 1 ms) before it sleeps.
pub fn controlWith(comptime C: type, t: anytype, flag: usize, timeout_ns: u64) !u64 {
    const spin: u64 = if (napping(t)) poll.nap_step_spin_ns else poll.step_spin_ns;
    return (try until(C, t, word(t, flag), .control, .{ .limit_ns = spin, .limit_polls = poll.step_spin_polls }, timeout_ns)).?;
}

/// TF_FLASHNEXT_TP_HOST_NAP=1, read once at the pair's start; a pair without the field keeps the existing waits.
pub fn napping(t: anytype) bool {
    return if (comptime @hasField(@TypeOf(t.*), "host_nap")) t.host_nap else false;
}

/// Until the word at `w` answers: the quarantine every poll, the transport at most once a millisecond, then the bound.
fn until(comptime C: type, t: anytype, w: *const u64, kind: enum { request, ack, control }, first: poll.Backoff, timeout_ns: ?u64) !?u64 {
    const began = C.now() catch |err| return quarantine(t, err);
    var backoff = first;
    var gate: failure.Gate = .{};
    while (true) {
        try failure.checkFailed(t);
        if (kind == .request and (t.quitting.load(.acquire) or t.stop.load(.acquire))) return null;
        const v = @atomicLoad(u64, w, .acquire);
        if (switch (kind) {
            .request => v >= t.req,
            .ack => v >> 1 >= t.req,
            .control => v >> 6 >= t.ctrl,
        }) return v;
        const now = C.now() catch |err| return quarantine(t, err);
        if (now < began) return quarantine(t, error.TpClockFailed);
        if (gate.due(now - began)) try failure.check(t);
        if (timeout_ns) |bound| if (now - began >= bound) return failure.timeout(t);
        backoff.pause(C, now - began);
    }
}

fn word(t: anytype, flag: usize) *const u64 {
    return @ptrCast(@alignCast(t.win.ptr + flag));
}

fn quarantine(t: anytype, err: anyerror) anyerror {
    failure.note(t, err);
    return err;
}
