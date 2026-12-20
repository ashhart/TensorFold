//! Opt-in high-water telemetry for Flash Next prompt scratch allocations.
const std = @import("std");

pub const Origin = enum(u8) {
    startup,
    target_prompt,
    target_runtime,
    prompt_window,
    mtp_prefill,
    mtp_runtime,
    dflash2_target,
    dflash2_verify,
    training,
    unknown,
};

const origin_count = @typeInfo(Origin).@"enum".field_names.len;
pub const width_bucket_rows = 128;
pub const width_bucket_count = 128; // Qwen4's admitted pass width is at most 16,384 rows.

pub const Counters = struct {
    max_pass_scratch_rows: u64 = 0,
    max_pass_scratch_device_bytes: u64 = 0,
    max_qsa_score_device_bytes: u64 = 0,
    max_pinned_staging_bytes: u64 = 0,
    scratch_allocation_attempts: u64 = 0,
    scratch_allocation_successes: u64 = 0,
    scratch_allocation_failures: u64 = 0,
    scratch_replacement_attempts: u64 = 0,
    scratch_replacement_successes: u64 = 0,
    scratch_replacement_failures: u64 = 0,
    score_allocation_attempts: u64 = 0,
    score_allocation_successes: u64 = 0,
    score_allocation_failures: u64 = 0,
    score_replacement_attempts: u64 = 0,
    score_replacement_successes: u64 = 0,
    score_replacement_failures: u64 = 0,
    scratch_allocation_attempts_by_origin: [origin_count]u64 = @splat(0),
    scratch_allocation_successes_by_origin: [origin_count]u64 = @splat(0),
    scratch_allocation_failures_by_origin: [origin_count]u64 = @splat(0),
    scratch_replacement_attempts_by_origin: [origin_count]u64 = @splat(0),
    scratch_replacement_successes_by_origin: [origin_count]u64 = @splat(0),
    scratch_replacement_failures_by_origin: [origin_count]u64 = @splat(0),
    scratch_max_bytes_by_origin: [origin_count]u64 = @splat(0),
    score_allocation_attempts_by_origin: [origin_count]u64 = @splat(0),
    score_allocation_successes_by_origin: [origin_count]u64 = @splat(0),
    score_allocation_failures_by_origin: [origin_count]u64 = @splat(0),
    score_replacement_attempts_by_origin: [origin_count]u64 = @splat(0),
    score_replacement_successes_by_origin: [origin_count]u64 = @splat(0),
    score_replacement_failures_by_origin: [origin_count]u64 = @splat(0),
    score_max_bytes_by_origin: [origin_count]u64 = @splat(0),
    direct_snapshot_live_bytes: u64 = 0,
    direct_snapshot_peak_bytes: u64 = 0,
    direct_snapshot_allocations: u64 = 0,
    direct_snapshot_drops: u64 = 0,
};

/// Enabled-only engine high waters; cuda.memory.usage tracks process-wide allocations separately.
pub const Telemetry = struct {
    enabled: bool = false,
    max_pass_scratch_rows: std.atomic.Value(u64) = .init(0),
    max_pass_scratch_device_bytes: std.atomic.Value(u64) = .init(0),
    max_qsa_score_device_bytes: std.atomic.Value(u64) = .init(0),
    max_pinned_staging_bytes: std.atomic.Value(u64) = .init(0),
    scratch_allocation_attempts: std.atomic.Value(u64) = .init(0),
    scratch_allocation_successes: std.atomic.Value(u64) = .init(0),
    scratch_allocation_failures: std.atomic.Value(u64) = .init(0),
    scratch_replacement_attempts: std.atomic.Value(u64) = .init(0),
    scratch_replacement_successes: std.atomic.Value(u64) = .init(0),
    scratch_replacement_failures: std.atomic.Value(u64) = .init(0),
    score_allocation_attempts: std.atomic.Value(u64) = .init(0),
    score_allocation_successes: std.atomic.Value(u64) = .init(0),
    score_allocation_failures: std.atomic.Value(u64) = .init(0),
    score_replacement_attempts: std.atomic.Value(u64) = .init(0),
    score_replacement_successes: std.atomic.Value(u64) = .init(0),
    score_replacement_failures: std.atomic.Value(u64) = .init(0),
    scratch_allocation_attempts_by_origin: [origin_count]std.atomic.Value(u64) = @splat(.init(0)),
    scratch_allocation_successes_by_origin: [origin_count]std.atomic.Value(u64) = @splat(.init(0)),
    scratch_allocation_failures_by_origin: [origin_count]std.atomic.Value(u64) = @splat(.init(0)),
    scratch_replacement_attempts_by_origin: [origin_count]std.atomic.Value(u64) = @splat(.init(0)),
    scratch_replacement_successes_by_origin: [origin_count]std.atomic.Value(u64) = @splat(.init(0)),
    scratch_replacement_failures_by_origin: [origin_count]std.atomic.Value(u64) = @splat(.init(0)),
    scratch_max_bytes_by_origin: [origin_count]std.atomic.Value(u64) = @splat(.init(0)),
    score_allocation_attempts_by_origin: [origin_count]std.atomic.Value(u64) = @splat(.init(0)),
    score_allocation_successes_by_origin: [origin_count]std.atomic.Value(u64) = @splat(.init(0)),
    score_allocation_failures_by_origin: [origin_count]std.atomic.Value(u64) = @splat(.init(0)),
    score_replacement_attempts_by_origin: [origin_count]std.atomic.Value(u64) = @splat(.init(0)),
    score_replacement_successes_by_origin: [origin_count]std.atomic.Value(u64) = @splat(.init(0)),
    score_replacement_failures_by_origin: [origin_count]std.atomic.Value(u64) = @splat(.init(0)),
    score_max_bytes_by_origin: [origin_count]std.atomic.Value(u64) = @splat(.init(0)),
    direct_snapshot_live_bytes: std.atomic.Value(u64) = .init(0),
    direct_snapshot_peak_bytes: std.atomic.Value(u64) = .init(0),
    direct_snapshot_allocations: std.atomic.Value(u64) = .init(0),
    direct_snapshot_drops: std.atomic.Value(u64) = .init(0),

    pub fn noteScratchAllocationAttempt(t: *Telemetry, origin: Origin) void {
        if (!t.enabled) return;
        _ = t.scratch_allocation_attempts.fetchAdd(1, .monotonic);
        _ = t.scratch_allocation_attempts_by_origin[@backingInt(origin)].fetchAdd(1, .monotonic);
    }

    pub fn noteScratchReplacementAttempt(t: *Telemetry, origin: Origin) void {
        if (!t.enabled) return;
        _ = t.scratch_replacement_attempts.fetchAdd(1, .monotonic);
        _ = t.scratch_replacement_attempts_by_origin[@backingInt(origin)].fetchAdd(1, .monotonic);
    }

    pub fn noteScratchAllocationFailure(t: *Telemetry, origin: Origin, replaced: bool) void {
        if (!t.enabled) return;
        const i: usize = @backingInt(origin);
        _ = t.scratch_allocation_failures.fetchAdd(1, .monotonic);
        _ = t.scratch_allocation_failures_by_origin[i].fetchAdd(1, .monotonic);
        if (replaced) {
            _ = t.scratch_replacement_failures.fetchAdd(1, .monotonic);
            _ = t.scratch_replacement_failures_by_origin[i].fetchAdd(1, .monotonic);
        }
    }

    pub fn recordScratch(t: *Telemetry, origin: Origin, rows: usize, scratch: anytype, replaced: bool) void {
        if (!t.enabled) return;
        var device_bytes: usize = 0;
        for (scratch.bufs.items) |buffer| device_bytes += buffer.len;
        const pinned_bytes = if (scratch.host) |host| host.bytes.len else 0;
        const i: usize = @backingInt(origin);
        _ = t.max_pass_scratch_rows.fetchMax(@intCast(rows), .monotonic);
        _ = t.max_pass_scratch_device_bytes.fetchMax(@intCast(device_bytes), .monotonic);
        _ = t.max_pinned_staging_bytes.fetchMax(@intCast(pinned_bytes), .monotonic);
        _ = t.scratch_allocation_successes.fetchAdd(1, .monotonic);
        _ = t.scratch_allocation_successes_by_origin[i].fetchAdd(1, .monotonic);
        _ = t.scratch_max_bytes_by_origin[i].fetchMax(@intCast(device_bytes), .monotonic);
        if (replaced) {
            _ = t.scratch_replacement_successes.fetchAdd(1, .monotonic);
            _ = t.scratch_replacement_successes_by_origin[i].fetchAdd(1, .monotonic);
        }
    }

    pub fn noteScoreAllocationAttempt(t: *Telemetry, origin: Origin) void {
        if (!t.enabled) return;
        _ = t.score_allocation_attempts.fetchAdd(1, .monotonic);
        _ = t.score_allocation_attempts_by_origin[@backingInt(origin)].fetchAdd(1, .monotonic);
    }

    pub fn noteScoreReplacementAttempt(t: *Telemetry, origin: Origin) void {
        if (!t.enabled) return;
        _ = t.score_replacement_attempts.fetchAdd(1, .monotonic);
        _ = t.score_replacement_attempts_by_origin[@backingInt(origin)].fetchAdd(1, .monotonic);
    }

    pub fn noteScoreAllocationFailure(t: *Telemetry, origin: Origin, replaced: bool) void {
        if (!t.enabled) return;
        const i: usize = @backingInt(origin);
        _ = t.score_allocation_failures.fetchAdd(1, .monotonic);
        _ = t.score_allocation_failures_by_origin[i].fetchAdd(1, .monotonic);
        if (replaced) {
            _ = t.score_replacement_failures.fetchAdd(1, .monotonic);
            _ = t.score_replacement_failures_by_origin[i].fetchAdd(1, .monotonic);
        }
    }

    pub fn recordScores(t: *Telemetry, origin: Origin, bytes: usize, replaced: bool) void {
        if (!t.enabled) return;
        const i: usize = @backingInt(origin);
        _ = t.max_qsa_score_device_bytes.fetchMax(@intCast(bytes), .monotonic);
        _ = t.score_allocation_successes.fetchAdd(1, .monotonic);
        _ = t.score_allocation_successes_by_origin[i].fetchAdd(1, .monotonic);
        _ = t.score_max_bytes_by_origin[i].fetchMax(@intCast(bytes), .monotonic);
        if (replaced) {
            _ = t.score_replacement_successes.fetchAdd(1, .monotonic);
            _ = t.score_replacement_successes_by_origin[i].fetchAdd(1, .monotonic);
        }
    }

    pub fn noteDirectSnapshotAllocation(t: *Telemetry, bytes: usize) void {
        if (!t.enabled) return;
        const live = t.direct_snapshot_live_bytes.fetchAdd(@intCast(bytes), .monotonic) + @as(u64, @intCast(bytes));
        _ = t.direct_snapshot_peak_bytes.fetchMax(live, .monotonic);
        _ = t.direct_snapshot_allocations.fetchAdd(1, .monotonic);
    }

    pub fn noteDirectSnapshotDrop(t: *Telemetry, bytes: usize) void {
        if (!t.enabled) return;
        const old = t.direct_snapshot_live_bytes.fetchSub(@intCast(bytes), .monotonic);
        std.debug.assert(old >= @as(u64, @intCast(bytes)));
        _ = t.direct_snapshot_drops.fetchAdd(1, .monotonic);
    }

    pub fn snapshot(t: *const Telemetry) Counters {
        var result: Counters = .{
            .max_pass_scratch_rows = t.max_pass_scratch_rows.load(.monotonic),
            .max_pass_scratch_device_bytes = t.max_pass_scratch_device_bytes.load(.monotonic),
            .max_qsa_score_device_bytes = t.max_qsa_score_device_bytes.load(.monotonic),
            .max_pinned_staging_bytes = t.max_pinned_staging_bytes.load(.monotonic),
            .scratch_allocation_attempts = t.scratch_allocation_attempts.load(.monotonic),
            .scratch_allocation_successes = t.scratch_allocation_successes.load(.monotonic),
            .scratch_allocation_failures = t.scratch_allocation_failures.load(.monotonic),
            .scratch_replacement_attempts = t.scratch_replacement_attempts.load(.monotonic),
            .scratch_replacement_successes = t.scratch_replacement_successes.load(.monotonic),
            .scratch_replacement_failures = t.scratch_replacement_failures.load(.monotonic),
            .score_allocation_attempts = t.score_allocation_attempts.load(.monotonic),
            .score_allocation_successes = t.score_allocation_successes.load(.monotonic),
            .score_allocation_failures = t.score_allocation_failures.load(.monotonic),
            .score_replacement_attempts = t.score_replacement_attempts.load(.monotonic),
            .score_replacement_successes = t.score_replacement_successes.load(.monotonic),
            .score_replacement_failures = t.score_replacement_failures.load(.monotonic),
            .direct_snapshot_live_bytes = t.direct_snapshot_live_bytes.load(.monotonic),
            .direct_snapshot_peak_bytes = t.direct_snapshot_peak_bytes.load(.monotonic),
            .direct_snapshot_allocations = t.direct_snapshot_allocations.load(.monotonic),
            .direct_snapshot_drops = t.direct_snapshot_drops.load(.monotonic),
        };
        for (0..origin_count) |i| {
            result.scratch_allocation_attempts_by_origin[i] = t.scratch_allocation_attempts_by_origin[i].load(.monotonic);
            result.scratch_allocation_successes_by_origin[i] = t.scratch_allocation_successes_by_origin[i].load(.monotonic);
            result.scratch_allocation_failures_by_origin[i] = t.scratch_allocation_failures_by_origin[i].load(.monotonic);
            result.scratch_replacement_attempts_by_origin[i] = t.scratch_replacement_attempts_by_origin[i].load(.monotonic);
            result.scratch_replacement_successes_by_origin[i] = t.scratch_replacement_successes_by_origin[i].load(.monotonic);
            result.scratch_replacement_failures_by_origin[i] = t.scratch_replacement_failures_by_origin[i].load(.monotonic);
            result.scratch_max_bytes_by_origin[i] = t.scratch_max_bytes_by_origin[i].load(.monotonic);
            result.score_allocation_attempts_by_origin[i] = t.score_allocation_attempts_by_origin[i].load(.monotonic);
            result.score_allocation_successes_by_origin[i] = t.score_allocation_successes_by_origin[i].load(.monotonic);
            result.score_allocation_failures_by_origin[i] = t.score_allocation_failures_by_origin[i].load(.monotonic);
            result.score_replacement_attempts_by_origin[i] = t.score_replacement_attempts_by_origin[i].load(.monotonic);
            result.score_replacement_successes_by_origin[i] = t.score_replacement_successes_by_origin[i].load(.monotonic);
            result.score_replacement_failures_by_origin[i] = t.score_replacement_failures_by_origin[i].load(.monotonic);
            result.score_max_bytes_by_origin[i] = t.score_max_bytes_by_origin[i].load(.monotonic);
        }
        return result;
    }

    pub fn widthBucket(rows: usize) ?usize {
        if (rows == 0 or rows > width_bucket_rows * width_bucket_count) return null;
        return (rows - 1) / width_bucket_rows;
    }
};

test "allocation telemetry distinguishes failures and successes by origin" {
    const t = std.testing;
    const origin = Origin.mtp_prefill;
    const i: usize = @backingInt(origin);
    var p: Telemetry = .{ .enabled = true };
    p.noteScratchReplacementAttempt(origin);
    p.noteScratchAllocationAttempt(origin);
    p.noteScratchAllocationFailure(origin, true);
    p.noteScoreReplacementAttempt(origin);
    p.noteScoreAllocationAttempt(origin);
    p.noteScoreAllocationFailure(origin, true);
    var c = p.snapshot();
    try t.expectEqual(@as(u64, 1), c.scratch_allocation_attempts);
    try t.expectEqual(@as(u64, 1), c.scratch_allocation_failures_by_origin[i]);
    try t.expectEqual(@as(u64, 1), c.scratch_replacement_failures_by_origin[i]);
    try t.expectEqual(@as(u64, 1), c.score_allocation_failures_by_origin[i]);
    p.noteScratchAllocationAttempt(origin);
    const Buffer = struct { len: usize };
    const Host = struct { bytes: []const u8 };
    const buffers = [_]Buffer{.{ .len = 1024 }};
    p.recordScratch(origin, 64, .{ .bufs = .{ .items = &buffers }, .host = @as(?Host, null) }, true);
    p.noteScoreAllocationAttempt(origin);
    p.recordScores(origin, 2048, true);
    c = p.snapshot();
    try t.expectEqual(@as(u64, 2), c.scratch_allocation_attempts_by_origin[i]);
    try t.expectEqual(@as(u64, 1), c.scratch_allocation_successes_by_origin[i]);
    try t.expectEqual(@as(u64, 1), c.scratch_replacement_successes_by_origin[i]);
    try t.expectEqual(@as(u64, 2), c.score_allocation_attempts_by_origin[i]);
    try t.expectEqual(@as(u64, 1), c.score_allocation_successes_by_origin[i]);
    try t.expectEqual(@as(u64, 1), c.score_replacement_successes_by_origin[i]);
}
