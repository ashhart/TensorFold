//! Sticky pair failure publication and the existing transport's atomic peer-down observation.
const std = @import("std");
pub const Probe = struct {
    ctx: *anyopaque,
    down: *const fn (*anyopaque) bool,
};
pub fn probe(ep: anytype) Probe {
    const T = @TypeOf(ep);
    const H = struct {
        fn down(ctx: *anyopaque) bool {
            const endpoint: T = @ptrCast(@alignCast(ctx));
            var byte: [1]u8 = undefined;
            return endpoint.peerStatus(1 - endpoint.config.rank, &byte) != null;
        }
    };
    return .{ .ctx = ep, .down = H.down };
}
pub fn note(t: anytype, err: anyerror) void {
    const why = if (t.peer_probe) |p| (if (p.down(p.ctx)) @TypeOf(t.*).silent_error else err) else err;
    _ = t.failure_code.cmpxchgStrong(0, @intFromError(why), .acq_rel, .acquire);
    t.failed.store(true, .release);
}
pub fn timeout(t: anytype) anyerror {
    note(t, @TypeOf(t.*).silent_error);
    return @TypeOf(t.*).silent_error;
}
pub fn cause(code: u32, fallback: anyerror) anyerror {
    return if (code != 0) @errorFromInt(@as(u16, @intCast(code))) else fallback;
}
pub fn name(t: anytype) ?[]const u8 {
    if (!t.failed.load(.acquire)) return null;
    const code = t.failure_code.load(.acquire);
    return @errorName(cause(code, @TypeOf(t.*).failure_default));
}
pub fn check(t: anytype) !void {
    if (t.failed.load(.acquire)) {
        const code = t.failure_code.load(.acquire);
        return cause(code, @TypeOf(t.*).failure_default);
    }
    if (t.peer_probe) |p| if (p.down(p.ctx)) {
        note(t, @TypeOf(t.*).silent_error);
        return @TypeOf(t.*).silent_error;
    };
}
/// Observe peer loss and release the last GPU exchange only after quarantine; healthy words stay untouched.
pub fn poll(t: anytype, word: *u64, value: u32) ?anyerror {
    var why: ?anyerror = null;
    if (!t.failed.load(.acquire)) check(t) catch |err| {
        why = err;
    };
    if (t.failed.load(.acquire)) {
        const seen: u32 = @truncate(@atomicLoad(u64, word, .acquire));
        if (@as(i32, @bitCast(seen -% value)) < 0) @atomicStore(u64, word, value, .release);
    }
    return why;
}
pub fn health(t: anytype, comptime Source: type) Source {
    const T = @TypeOf(t);
    const H = struct {
        fn of(ctx: *anyopaque) T {
            return @ptrCast(@alignCast(ctx));
        }
        fn read(ctx: *anyopaque) bool {
            return name(of(ctx)) == null;
        }
        fn reason(ctx: *anyopaque) ?[]const u8 {
            return name(of(ctx));
        }
        fn stop(ctx: *anyopaque) ?[]const u8 {
            const p = of(ctx);
            if (p.rank != 1) return null;
            if (name(p)) |why| return why;
            return if (p.follower_done.load(.acquire)) "PairLeadClosed" else null;
        }
    };
    return .{ .ctx = t, .read = H.read, .reason = H.reason, .stop = H.stop };
}

pub fn state(t: anytype, comptime State: type) State {
    return .{ .failed = &t.failed, .quitting = &t.quitting, .stop = &t.stop, .peer = t.peer_probe, .cause = &t.failure_code };
}
