//! Rank 0's word at GLM's chunk gate (cuda_lanes' cancel hook): a cancel, or a warm pass's yield to foreground work.
const std = @import("std");
const lanes = @import("lanes");

/// The ranks' all-reduce then stops every rank's pass before the same chunk, which keeps its completed prefix.
pub fn stop(s: *const lanes.Stream) bool {
    return s.isCancelled() or s.yields();
}

/// Stop before claiming a slot, sending rank steps or restoring a snapshot; cancel wins over yield.
pub fn beforeOpen(s: *const lanes.Stream) error{ Cancelled, Yielded }!void {
    if (s.isCancelled()) return error.Cancelled;
    if (s.yields()) return error.Yielded;
}

/// Map a mid-pass chunk-gate cancellation on rank 0 back to `error.Yielded` when a warm pass gave way.
pub fn finishError(s: *const lanes.Stream, err: anyerror) anyerror {
    if (err == error.Cancelled and !s.isCancelled() and s.yields()) return error.Yielded;
    return err;
}

test "GLM warm turns: prefill: a foreground arrival stops a warm pass at its next chunk, as a cancel does" {
    const Flag = struct {
        value: bool = false,
        fn check(p: *anyopaque) bool {
            return @as(*@This(), @ptrCast(@alignCast(p))).value;
        }
    };
    var cancelled: Flag = .{};
    var arrival: Flag = .{};
    var stream: lanes.Stream = undefined;
    stream.cancel_check = .{ .ptr = &cancelled, .check = Flag.check };
    stream.yield_check = .{ .ptr = &arrival, .check = Flag.check };
    try std.testing.expect(!stop(&stream));
    try beforeOpen(&stream);
    try std.testing.expectEqual(error.Cancelled, finishError(&stream, error.Cancelled));
    arrival.value = true;
    try std.testing.expect(stop(&stream));
    try std.testing.expectError(error.Yielded, beforeOpen(&stream));
    try std.testing.expectEqual(error.Yielded, finishError(&stream, error.Cancelled));
    try std.testing.expectEqual(error.GpuFailed, finishError(&stream, error.GpuFailed));
    cancelled.value = true;
    try std.testing.expectError(error.Cancelled, beforeOpen(&stream));
    try std.testing.expectEqual(error.Cancelled, finishError(&stream, error.Cancelled));
    arrival.value = false;
    try std.testing.expect(stop(&stream));
    try std.testing.expectError(error.Cancelled, beforeOpen(&stream));
    stream.cancel_check = null;
    stream.yield_check = null;
    try std.testing.expect(!stop(&stream));
    try beforeOpen(&stream);
}
