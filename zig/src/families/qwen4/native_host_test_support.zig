//! Shared completion waits for Qwen4 native host tests.
const std = @import("std");

pub fn waitFor(b: anytype, failed: bool) !void {
    const until = std.Io.Timestamp.now(std.testing.io, .awake).addDuration(.fromSeconds(15));
    while (!b.done.load(.acquire)) {
        if (std.Io.Timestamp.now(std.testing.io, .awake).nanoseconds > until.nanoseconds) return error.Qwen4HostTestTimeout;
        try std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake);
    }
    try std.testing.expectEqual(failed, b.failed);
}
