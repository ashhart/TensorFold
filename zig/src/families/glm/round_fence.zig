//! A failed GLM round's recovery on the engine's shared event: its own counter, never one a still-running buffer owns.

/// After round `own` failed: waits out `queued`, then raises `event` to `own` or a failed queued counter, never down.
pub fn release(event: anytype, own: u64, queued: anytype, counters: []const u64) void {
    var top = own;
    for (queued, counters) |pending, ev| if (pending) |cb| {
        cb.wait();
        if (cb.failure() != null) top = @max(top, ev);
    };
    if (event.value() < top) event.set(top);
}
