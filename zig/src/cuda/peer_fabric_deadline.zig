//! A host watchdog covers driver calls and cleanup as well as polling; the timeout action owns fail-stop custody.
const std = @import("std");
const sys = @import("sys");
pub const Clock = struct {
    pub fn now(_: Clock) u64 {
        var ts: sys.c.timespec = undefined;
        if (sys.c.clock_gettime(sys.c.CLOCK.MONOTONIC, &ts) != 0 or ts.sec < 0) return std.math.maxInt(u64);
        return @as(u64, @intCast(ts.sec)) *| 1000 +| @as(u64, @intCast(ts.nsec)) / std.time.ns_per_ms;
    }
    pub fn pause(_: Clock) void {
        const ts: sys.c.timespec = .{ .sec = 0, .nsec = std.time.ns_per_ms };
        _ = sys.c.nanosleep(&ts, null);
    }
};
pub const Stop = struct {
    rank: usize,
    world: usize,
    pub fn expired(s: Stop) noreturn {
        std.log.err("PeerFabricTimeout: rank {d}/{d}; refusing startup and stopping before pending GPU memory can be freed", .{ s.rank, s.world });
        std.c._exit(1);
    }
};
pub fn run(clock: anytype, limit_ms: u64, action: anytype, args: anytype, comptime work: anytype) !void {
    const Guard = struct {
        const State = enum(u8) { waiting, finished, expired };
        state: std.atomic.Value(State) = .init(.waiting),
        clock: @TypeOf(clock),
        action: @TypeOf(action),
        start: u64,
        limit: u64,
        fn expire(g: *@This()) void {
            if (g.state.cmpxchgStrong(.waiting, .expired, .acq_rel, .acquire) == null) g.action.expired();
        }
        fn watch(g: *@This()) void {
            while (g.state.load(.acquire) == .waiting) {
                if (g.clock.now() -| g.start >= g.limit) {
                    g.expire();
                    return;
                }
                g.clock.pause();
            }
        }
        fn finish(g: *@This()) bool {
            if (g.clock.now() -| g.start >= g.limit) g.expire();
            return g.state.cmpxchgStrong(.waiting, .finished, .acq_rel, .acquire) != null;
        }
    };
    var guard: Guard = .{ .clock = clock, .action = action, .start = clock.now(), .limit = limit_ms };
    if (guard.start == std.math.maxInt(u64) or limit_ms == 0) return error.PeerFabricTimeout;
    const watcher = try std.Thread.spawn(.{}, Guard.watch, .{&guard});
    const result = work(args);
    const expired = guard.finish();
    watcher.join();
    if (expired) return error.PeerFabricTimeout;
    return result;
}
