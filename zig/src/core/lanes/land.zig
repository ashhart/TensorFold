//! Landing a stream's queued one-token draw: a forced token takes its place, and the draw is still read (#8073).
const Engine = @import("engine.zig").Engine;
const be = @import("backend.zig");
const Stream = @import("stream.zig").Stream;

/// The token in place of `s`'s queued draw; with `next`, the step after it is queued before the draw is read.
pub fn land(e: *Engine, s: *Stream, next: bool) !u32 {
    const queued = s.inflight.?;
    const forced = try e.forcedNext(s); // a failure leaves the draw queued: the stream's release reads it
    s.inflight = null;
    const feed: be.Feed = if (forced) |t| .{ .value = t } else .{ .handle = queued };
    if (next) e.queueNext(s, feed) catch |err| {
        _ = e.backend.read(queued) catch 0; // an unwinding round still gives the draw's ring slot back
        return err;
    };
    const drawn = try e.backend.read(queued); // a ring holds an unread draw's slot until the ring wraps onto it
    if (forced == null) if (s.proposer) |pr| pr.round(1, 0);
    return forced orelse drawn;
}
