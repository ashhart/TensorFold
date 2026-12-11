//! A queued one-row flight that cannot stage its uploads takes the synchronous step instead of failing the reply.
const std = @import("std");

/// Staging errors come before anything is encoded or committed, so the runner is unchanged and the sync step is safe.
pub fn staging(err: anyerror) bool {
    return err == error.FlightStageOverflow;
}

/// Runs `ctx.queued()`; a staging error runs `ctx.sync()` instead, and any other error is returned.
pub fn queueOrStep(ctx: anytype) anyerror!u64 {
    return ctx.queued() catch |err| if (staging(err)) ctx.sync() else err;
}

const Fake = struct {
    queued_result: anyerror!u64,
    sync_calls: *usize,
    fn queued(f: Fake) anyerror!u64 {
        return f.queued_result;
    }
    fn sync(f: Fake) anyerror!u64 {
        f.sync_calls.* += 1;
        return 77;
    }
};

test "qwen27 flight fallback: a stage overflow takes the sync step" {
    var calls: usize = 0;
    try std.testing.expectEqual(@as(u64, 77), try queueOrStep(Fake{ .queued_result = error.FlightStageOverflow, .sync_calls = &calls }));
    try std.testing.expectEqual(@as(usize, 1), calls);
}

test "qwen27 flight fallback: a queued handle skips the sync step" {
    var calls: usize = 0;
    try std.testing.expectEqual(@as(u64, 5), try queueOrStep(Fake{ .queued_result = 5, .sync_calls = &calls }));
    try std.testing.expectEqual(@as(usize, 0), calls);
}

test "qwen27 flight fallback: other errors still fail the step" {
    var calls: usize = 0;
    inline for (.{ error.RoundNotReady, error.CachePositionDiffers, error.NoSuchToken, error.OutOfMemory }) |e| {
        try std.testing.expectError(e, queueOrStep(Fake{ .queued_result = e, .sync_calls = &calls }));
    }
    try std.testing.expectEqual(@as(usize, 0), calls);
}
