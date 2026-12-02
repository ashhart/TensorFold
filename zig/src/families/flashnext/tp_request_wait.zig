//! Rank one's idle wait observes the same quarantined transport state as an in-flight host handoff.
const std = @import("std");
const platform = @import("sys");
const host_wait = @import("tp_host_wait.zig");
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

pub fn ack(t: anytype, flag: usize) !bool {
    const t0 = platform.c.mach_absolute_time();
    while (true) {
        try failure.check(t);
        const v = @atomicLoad(u64, @as(*const u64, @ptrCast(@alignCast(t.win.ptr + flag))), .acquire);
        if (v >> 1 >= t.req) return v >> 1 == t.req and v & 1 != 0;
        // 300 s: rank 1 may still be loading.
        if (platform.c.mach_absolute_time() - t0 > 7_200_000_000) return failure.timeout(t);
        std.atomic.spinLoopHint();
    }
}
