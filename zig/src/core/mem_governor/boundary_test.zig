//! Boundary controls: full-range retry inputs, a zero reported budget and a chunk past a u32 prompt's last token.
const std = @import("std");
const mg = @import("mem_governor.zig");
const a = std.testing.allocator;

test "governor bounds: retry intervals stay inside the clamp across the full u32 range" {
    const max = std.math.maxInt(u32);
    for ([_]u32{ max, max - 1, max - 4 }) |lo| {
        for ([_]mg.PressureStage{ .normal, .warn, .shed, .critical }) |stage| {
            try std.testing.expectEqual(max, mg.computeRetryAfter(stage, 10_000, .{}, lo, max));
            try std.testing.expectEqual(lo, mg.computeRetryAfter(stage, 0, .{}, lo, lo));
        }
    }
    try std.testing.expectEqual(@as(u32, 1), mg.computeRetryAfter(.critical, 10_000, .{}, 0, 0));
    try std.testing.expectEqual(@as(u32, 12), mg.computeRetryAfter(.critical, 10_000, .{}, 1, 30));
}

test "governor bounds: a chunk past the last token of a u32 prompt is refused before any allocation" {
    var session = try mg.PrefillSession.init(1, 128, 0, std.math.maxInt(u32), 2, @splat(0));
    defer session.deinit(a);
    session.committed_tokens = std.math.maxInt(u32) - 1;
    const lineage = session.lineage_hash;
    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    const start = session.committed_tokens;
    try std.testing.expectError(error.ChunkExceedsPrompt, session.beginChunk(failing.allocator(), start, 2, &.{7}, 16));
    try std.testing.expectEqual(@as(usize, 0), failing.alloc_index);
    try std.testing.expect(session.staged == null);
    try std.testing.expectEqualSlices(u8, &lineage, &session.lineage_hash);
    try session.beginChunk(a, session.committed_tokens, 1, &.{7}, 16);
    _ = try session.commitChunk(a, &.{42}, &.{1});
    try std.testing.expectEqual(std.math.maxInt(u32), session.committed_tokens);
    try std.testing.expectEqual(mg.SessionState.completed, session.state);
}

test "governor bounds: an enabled governor reads a zero budget as full; a disabled one still bypasses" {
    try std.testing.expectEqual(@as(u16, 10_000), mg.ratioBps(0, 0));
    var enabled = try mg.Governor.init(.active(10_000));
    defer enabled.deinit(a);
    const zero: mg.MemoryTelemetry = .{ .total_budget_bytes = 0 };
    try std.testing.expect(!enabled.checkAdmissionWithTelemetry(.{}, zero).isAdmitted());
    try std.testing.expectEqual(mg.PressureStage.critical, enabled.machine.sample(zero).stage);
    try std.testing.expect(enabled.checkAdmissionWithTelemetry(.{ .kind = .decode_continuation }, zero).isAdmitted());
    var disabled = mg.Governor.initDisabled();
    defer disabled.deinit(a);
    const huge: mg.AdmissionRequest = .{ .estimated_bytes = std.math.maxInt(u64) };
    try std.testing.expect(disabled.checkAdmissionWithTelemetry(huge, zero).isAdmitted());
}
