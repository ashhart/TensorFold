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
/// The first failure, named by what happened: the transport's notice or a failed post is the peer down.
pub fn note(t: anytype, err: anyerror) void {
    const T = @TypeOf(t.*);
    const why = if (err == error.PeerDown or down(t)) T.down_error else err;
    _ = t.failure_code.cmpxchgStrong(0, @intFromError(why), .acq_rel, .acquire);
    t.failed.store(true, .release);
}
fn down(t: anytype) bool {
    const p = t.peer_probe orelse return false;
    return p.down(p.ctx);
}
pub fn timeout(t: anytype) anyerror {
    note(t, @TypeOf(t.*).silent_error);
    return recorded(t);
}
pub fn cause(code: u32, fallback: anyerror) anyerror {
    return if (code != 0) @errorFromInt(@as(u16, @intCast(code))) else fallback;
}
fn recorded(t: anytype) anyerror {
    return cause(t.failure_code.load(.acquire), @TypeOf(t.*).failure_default);
}
pub fn name(t: anytype) ?[]const u8 {
    if (!t.failed.load(.acquire)) return null;
    return @errorName(recorded(t));
}
/// The quarantine alone, for a hot path: no transport call.
pub fn checkFailed(t: anytype) !void {
    if (t.failed.load(.acquire)) return recorded(t);
}
/// The quarantine, then the transport's peer status; a down peer is quarantined by its name.
pub fn check(t: anytype) !void {
    try checkFailed(t);
    if (down(t)) {
        note(t, @TypeOf(t.*).down_error);
        return recorded(t);
    }
}
/// A request's error after a pair failure is that failure's name; a failed post quarantines the pair first.
pub fn named(t: anytype, err: anyerror) anyerror {
    if (err == error.PeerDown) note(t, err);
    return if (t.failed.load(.acquire)) recorded(t) else err;
}
/// Waits read the transport's peer status at most once a millisecond of waiting: a short healthy handoff never does.
pub const Gate = struct {
    pub const every_ns = std.time.ns_per_ms;
    at_ns: u64 = 0,
    pub fn due(g: *Gate, elapsed_ns: u64) bool {
        if (elapsed_ns -% g.at_ns < every_ns) return false;
        g.at_ns = elapsed_ns;
        return true;
    }
};
/// Set when a teardown keeps GPU backing after an incomplete command buffer: the process exits without freeing it.
pub var retained: std.atomic.Value(bool) = .init(false);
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
        /// Rank 0 also reads the transport: an idle peer's goodbye is a 503 at once; rank 1 leaves it to its follower.
        fn read(ctx: *anyopaque) bool {
            const p = of(ctx);
            if (p.rank == 0) check(p) catch {};
            return name(p) == null;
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
