//! Rank one's idle wait observes the same quarantined transport state as an in-flight host handoff.
const std = @import("std");
const platform = @import("sys");
const host_wait = @import("tp_host_wait.zig");
const poll = @import("tp_poll.zig");
const words = @import("fabric").words;
const failure = @import("../../core/peer_failure.zig");
pub const Request = struct { head: *const [64]u8, tokens: [*]const u32 };
pub fn waiting(t: anytype, flag: usize) bool {
    failure.check(t) catch return true;
    const word: *const u64 = @ptrCast(@alignCast(t.win.ptr + flag));
    return t.quitting.load(.acquire) or @atomicLoad(u64, word, .acquire) > t.req;
}
pub fn wait(t: anytype, flag: usize, data: usize) !?Request {
    t.req += 1;
    const word: *const u64 = @ptrCast(@alignCast(t.win.ptr + flag));
    if (t.sync.event != null) {
        host_wait.wait(word, t.req, failure.state(t, host_wait.State), 300 * std.time.ns_per_s) catch |err| {
            if (err == error.TpStopping) return null;
            t.sync.failure = err;
            failure.note(t, err);
            return err;
        };
        return .{ .head = @ptrCast(t.win.ptr + data), .tokens = @ptrCast(@alignCast(t.win.ptr + data + 64)) };
    }
    var spins: usize = 0;
    while (true) {
        try failure.check(t);
        if (t.quitting.load(.acquire) or t.stop.load(.acquire)) return null;
        if (@atomicLoad(u64, word, .acquire) >= t.req) {
            try failure.check(t);
            return .{ .head = @ptrCast(t.win.ptr + data), .tokens = @ptrCast(@alignCast(t.win.ptr + data + 64)) };
        }
        spins += 1;
        if (spins > 100_000) {
            const ts: platform.c.timespec = .{ .sec = 0, .nsec = 50_000 };
            _ = platform.c.nanosleep(&ts, null);
        } else std.atomic.spinLoopHint();
    }
}

/// Rank 0's wait for rank 1's answer: 300 s, since rank 1 may still be loading.
pub fn ack(t: anytype, flag: usize) !bool {
    return ackWith(struct {
        pub const now = words.checkedNowNs;
        pub const pause = words.pause;
    }, t, flag, 300 * std.time.ns_per_s);
}

/// Polls briefly, then sleeps between polls, as the short host handoffs do; a peer-down notice ends it by name.
pub fn ackWith(comptime Clock: type, t: anytype, flag: usize, timeout_ns: u64) !bool {
    const word: *const u64 = @ptrCast(@alignCast(t.win.ptr + flag));
    const began = Clock.now() catch |err| return quarantine(t, err);
    var backoff: poll.Backoff = .{};
    while (true) {
        try failure.check(t);
        const v = @atomicLoad(u64, word, .acquire);
        if (v >> 1 >= t.req) return v >> 1 == t.req and v & 1 != 0;
        const now = Clock.now() catch |err| return quarantine(t, err);
        if (now < began) return quarantine(t, error.TpClockFailed);
        if (now - began >= timeout_ns) return failure.timeout(t);
        backoff.pause(Clock, now - began);
    }
}

fn quarantine(t: anytype, err: anyerror) anyerror {
    failure.note(t, err);
    return err;
}
