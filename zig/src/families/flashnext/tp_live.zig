//! Liveness while the pair is idle: MCDMA notices a lost peer only when a transfer fails, and an idle pair sends none.
const std = @import("std");
const words = @import("fabric").words;
const failure = @import("../../core/peer_failure.zig");

/// A beat a second, a look four times a second; a peer silent for 5 s while this rank is idle is lost.
pub const beat_ns = std.time.ns_per_s;
pub const tick_ns = 250 * std.time.ns_per_ms;
pub const silent_ns = 5 * std.time.ns_per_s;
/// Teardown's transport calls (rank 0's last request, the final flush) end within this, peer or no peer.
pub const teardown_ns = 2 * std.time.ns_per_s;

/// No beat and no judgement while a paired request runs: the decode path does no liveness work.
pub const Live = struct {
    thread: ?std.Thread = null,
    flag: usize = 0, // the window word the peer beats into
    active: std.atomic.Value(bool) = .init(false),
    halt: std.atomic.Value(bool) = .init(false),
    beats: u64 = 0,
    sent_ns: u64 = 0,
    seen: u64 = 0,
    seen_ns: u64 = 0,

    pub fn busy(l: *Live) void {
        l.active.store(true, .release);
    }
    pub fn idle(l: *Live) void {
        l.active.store(false, .release);
    }

    /// Served speed-up mode, both ranks after warm-up: the beat thread runs until `stop`.
    pub fn start(l: *Live, t: anytype) !void {
        return l.startAt(t, @TypeOf(t.*).live_flag);
    }
    pub fn startAt(l: *Live, t: anytype, flag: usize) !void {
        if (l.thread != null) return;
        l.flag = flag;
        l.halt.store(false, .release);
        l.seen_ns = try words.checkedNowNs();
        l.thread = try std.Thread.spawn(.{}, Run(@TypeOf(t)).go, .{t});
    }
    pub fn stop(l: *Live) void {
        l.halt.store(true, .release);
        if (l.thread) |th| th.join();
        l.thread = null;
    }

    fn Run(comptime T: type) type {
        return struct {
            fn go(t: T) void {
                while (!t.live.halt.load(.acquire)) {
                    t.live.step(t, words.checkedNowNs() catch return);
                    var slept: u64 = 0; // in slices, so a stop waits 10 ms at most
                    while (slept < tick_ns and !t.live.halt.load(.acquire)) : (slept += 10 * std.time.ns_per_ms)
                        words.pause(10 * std.time.ns_per_ms);
                }
            }
        };
    }

    /// One look at `now`: beat when due, then judge the peer's beat; a busy spell restarts the peer's grace.
    pub fn step(l: *Live, t: anytype, now: u64) void {
        if (t.failed.load(.acquire)) return;
        if (l.active.load(.acquire)) {
            l.seen_ns = now;
            return;
        }
        if (l.beats == 0 or now -% l.sent_ns >= beat_ns) {
            l.beats += 1;
            l.sent_ns = now;
            t.rd.signal(t.peer, l.flag, l.beats) catch |err| return failure.note(t, err);
        }
        if (t.rank == 0) failure.check(t) catch return; // rank 1 reads a goodbye in its request wait
        const v = @atomicLoad(u64, @as(*const u64, @ptrCast(@alignCast(t.win.ptr + l.flag))), .acquire);
        if (v != l.seen) {
            l.seen = v;
            l.seen_ns = now;
        } else if (now -% l.seen_ns >= silent_ns) {
            std.log.warn("pair rank {d}: no beat from the peer for {d} s while idle: it is gone; restart both", .{ t.rank, (now -% l.seen_ns) / std.time.ns_per_s });
            failure.note(t, @TypeOf(t.*).silent_error);
        }
    }
};

/// Before teardown's transport calls: no more beats, and none waits MCDMA's 60 s for a peer that is gone.
pub fn teardown(t: anytype) void {
    t.live.stop();
    const now = words.checkedNowNs() catch return;
    t.rd.setDeadline(now + teardown_ns);
}
