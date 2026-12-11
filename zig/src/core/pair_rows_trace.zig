//! Host-side relay-stage timings for TF_Q27_PAIR_TRACE: the seam loop's wall-time ledger.
const std = @import("std");
const platform = @import("sys");

var ticks_cache: std.atomic.Value(u64) = .init(0);
var warned = false;

/// The host timebase's ticks per millisecond, asked once for the trace and every pair deadline alike (`pair_rows.zig`).
pub fn ticksPerMs() u64 {
    const known = ticks_cache.load(.monotonic);
    if (known != 0) return known;
    var info: platform.c.mach_timebase_info_data = .{ .numer = 0, .denom = 0 };
    // the one 24 MHz fallback, uncached on a transient failure so a later call retries the real timebase
    if (platform.c.mach_timebase_info(&info) != 0 or info.numer == 0 or info.denom == 0) {
        if (!warned) {
            warned = true; // a trace at the assumed rate says so once: mis-scaled microseconds stay diagnosable
            std.log.warn("pair rows trace: mach_timebase_info failed; assuming 24 MHz until it recovers", .{});
        }
        return 24_000;
    }
    const ticks = @max(1, @as(u64, @intCast(@as(u128, info.denom) * 1_000_000 / info.numer)));
    ticks_cache.store(ticks, .monotonic);
    return ticks;
}

/// Host-side atomic-step timings for TF_Q27_PAIR_TRACE: where a relayed seam's wall time goes.
pub const Trace = struct {
    n: u64 = 0,
    /// Step 1: from the loop top to posted(x) — encode/commit lag while the seam is queued.
    post_wait: u64 = 0,
    /// Step 2: the writeSignalFrom call itself (kext submit, no flush).
    submit: u64 = 0,
    /// Step 3: from submit to the peer's flag word reaching x (the peer land RTT).
    peer_wait: u64 = 0,

    /// The mean over the last `n` exchanges, the TF_Q27_PAIR_TRACE_EVERY that ended them.
    pub fn log(t: *Trace, rank: u32, n: u64) void {
        const us = struct {
            fn f(ticks: u64, count: u64) u64 {
                return if (count == 0) 0 else ticks * 1000 / (count * ticksPerMs());
            }
        }.f;
        std.log.info("pair rank {d}: trace n={d} post_wait={d}us submit={d}us peer_wait={d}us sum={d}us/exchange", .{
            rank, t.n, us(t.post_wait, n), us(t.submit, n), us(t.peer_wait, n), us(t.post_wait + t.submit + t.peer_wait, n),
        });
        t.post_wait = 0;
        t.submit = 0;
        t.peer_wait = 0;
    }
};

test "the trace's milliseconds follow the host clock, not a 24 MHz assumption" {
    // a 40 ms sleep reads as 40 ms: the conversion is pinned to the host timer, not to the counter's advertised rate
    const start = platform.c.mach_absolute_time();
    std.Io.sleep(std.testing.io, .fromMilliseconds(40), .awake) catch {};
    const ms = (platform.c.mach_absolute_time() - start) / ticksPerMs();
    try std.testing.expect(ms >= 20 and ms <= 200);
}
