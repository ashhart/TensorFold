//! A stream leaving the rounds between two of them and coming back: handed to another driver, taken over, cancelled.
const Engine = @import("engine.zig").Engine;
const Stream = @import("stream.zig").Stream;
const trail = @import("trail.zig");
const lone_costs = @import("lone_costs.zig");

/// Take over a stream another driver decoded so far: its cache settled, `pending` and `cache_len` set, no drafts held.
pub fn adopt(e: *Engine, s: *Stream) !void {
    try e.live.append(e.gpa, s);
}

/// Give a live stream to another driver between rounds, its round state dropped (adopt takes it back); not preempted.
pub fn detach(e: *Engine, s: *Stream) bool {
    e.settleOrKeep(); // its round concluded first, if one is in flight
    if (s.inflight != null or s.finished or (s.paused and e.preempt.holds(s))) return false;
    for (e.live.items, 0..) |x, i| {
        if (x != s) continue;
        _ = e.live.orderedRemove(i);
        e.late.cancel(s);
        s.dropRoundState(e.gpa);
        return true;
    }
    return false;
}

/// Release a cancelled stream between rounds: no pending draws or drafts.
pub fn discard(e: *Engine, s: *Stream) void {
    e.settleOrKeep(); // a pipelined round in flight concludes before the cancel
    s.finished = true;
    s.reason = .cancelled;
    for (e.live.items, 0..) |x, i| {
        if (x == s) {
            _ = e.live.orderedRemove(i);
            break;
        }
    }
    e.release(s);
    e.sweep() catch {}; // its release may have ended another (a backend's paused stream that could not move)
}

/// Reaps finished streams before the host frees their jobs; tracing failure cannot interrupt cleanup.
pub fn sweep(e: *Engine) !void {
    var failure: ?anyerror = null;
    var again = true;
    while (again) {
        again = false;
        var i: usize = 0;
        while (i < e.live.items.len) {
            const s = e.live.items[i];
            if (s.finished) {
                _ = e.live.orderedRemove(i);
                trail.finish(e, s) catch |err| {
                    if (failure == null) failure = err;
                };
                e.release(s);
                again = true;
            } else i += 1;
        }
    }
    if (failure) |err| return err;
}
