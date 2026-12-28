//! Software counters and allocation accounting for recurrent rollback frames.
const std = @import("std");
pub const metric_window_limit = 16;
pub const RotationCopy = enum { begin, commit, abort, snapshot_capture, snapshot_restore };
pub const RotationMetrics = struct {
    recurrent_d2d_copy_bytes: u64 = 0,
    recurrent_copy_begin_bytes: u64 = 0,
    recurrent_copy_commit_bytes: u64 = 0,
    recurrent_copy_abort_bytes: u64 = 0,
    recurrent_copy_snapshot_capture_bytes: u64 = 0,
    recurrent_copy_snapshot_restore_bytes: u64 = 0,
    snapshot_copy_bytes: u64 = 0,
    snapshot_capture_bytes: u64 = 0,
    snapshot_restore_bytes: u64 = 0,
    recurrent_kernel_store_bytes: u64 = 0,
    rollback_projection_copy_bytes: u64 = 0,
    rollback_reserved_projection_bytes: u64 = 0,
    rollback_resident_projection_bytes: u64 = 0,
    peak_rollback_projection_allocated_bytes: u64 = 0,
    baseline_recurrent_frame_bytes: u64 = 0,
    split_candidate_storage_bytes: u64 = 0,
    nonrecurrent_rollback_frame_bytes: u64 = 0,
    device_allocated_bytes: u64 = 0,
    device_reserved_bytes: u64 = 0,
    diagnostic_allocated_bytes: u64 = 0,
    diagnostic_host_allocated_bytes: u64 = 0,
    diagnostic_budget_bytes: u64 = 0,
    allocated_high_water_by_window: [metric_window_limit + 1]u64 = @splat(0),
    reserved_high_water_by_window: [metric_window_limit + 1]u64 = @splat(0),
    diagnostic_high_water_by_window: [metric_window_limit + 1]u64 = @splat(0),
    replay_rows: u64 = 0,
    replay_launches: u64 = 0,
    full_accepts: u64 = 0,
    partial_accepts: u64 = 0,
    zero_accepts: u64 = 0,
    verification_rounds_by_width: [metric_window_limit + 1]u64 = @splat(0),
    accepted_by_window_and_rows: [metric_window_limit + 1][metric_window_limit + 1]u64 = @splat(@splat(0)),
    replay_rows_by_window_and_accept: [metric_window_limit + 1][metric_window_limit + 1]u64 = @splat(@splat(0)),
    untracked_wide_windows: u64 = 0,
    pub fn merge(into: *RotationMetrics, other: RotationMetrics) void {
        into.recurrent_d2d_copy_bytes +|= other.recurrent_d2d_copy_bytes;
        into.recurrent_copy_begin_bytes +|= other.recurrent_copy_begin_bytes;
        into.recurrent_copy_commit_bytes +|= other.recurrent_copy_commit_bytes;
        into.recurrent_copy_abort_bytes +|= other.recurrent_copy_abort_bytes;
        into.recurrent_copy_snapshot_capture_bytes +|= other.recurrent_copy_snapshot_capture_bytes;
        into.recurrent_copy_snapshot_restore_bytes +|= other.recurrent_copy_snapshot_restore_bytes;
        into.snapshot_copy_bytes +|= other.snapshot_copy_bytes;
        into.snapshot_capture_bytes +|= other.snapshot_capture_bytes;
        into.snapshot_restore_bytes +|= other.snapshot_restore_bytes;
        into.recurrent_kernel_store_bytes +|= other.recurrent_kernel_store_bytes;
        into.rollback_projection_copy_bytes +|= other.rollback_projection_copy_bytes;
        into.rollback_reserved_projection_bytes +|= other.rollback_reserved_projection_bytes;
        into.rollback_resident_projection_bytes +|= other.rollback_resident_projection_bytes;
        into.peak_rollback_projection_allocated_bytes +|= other.peak_rollback_projection_allocated_bytes;
        into.baseline_recurrent_frame_bytes +|= other.baseline_recurrent_frame_bytes;
        into.split_candidate_storage_bytes +|= other.split_candidate_storage_bytes;
        into.nonrecurrent_rollback_frame_bytes +|= other.nonrecurrent_rollback_frame_bytes;
        into.device_allocated_bytes +|= other.device_allocated_bytes;
        into.device_reserved_bytes +|= other.device_reserved_bytes;
        into.diagnostic_allocated_bytes +|= other.diagnostic_allocated_bytes;
        into.diagnostic_host_allocated_bytes +|= other.diagnostic_host_allocated_bytes;
        into.diagnostic_budget_bytes +|= other.diagnostic_budget_bytes;
        into.replay_rows +|= other.replay_rows;
        into.replay_launches +|= other.replay_launches;
        into.full_accepts +|= other.full_accepts;
        into.partial_accepts +|= other.partial_accepts;
        into.zero_accepts +|= other.zero_accepts;
        into.untracked_wide_windows +|= other.untracked_wide_windows;
        for (0..metric_window_limit + 1) |width| {
            into.verification_rounds_by_width[width] +|= other.verification_rounds_by_width[width];
            into.allocated_high_water_by_window[width] +|= other.allocated_high_water_by_window[width];
            into.reserved_high_water_by_window[width] +|= other.reserved_high_water_by_window[width];
            into.diagnostic_high_water_by_window[width] +|= other.diagnostic_high_water_by_window[width];
            for (0..metric_window_limit + 1) |accepted| {
                into.accepted_by_window_and_rows[width][accepted] +|= other.accepted_by_window_and_rows[width][accepted];
                into.replay_rows_by_window_and_accept[width][accepted] +|= other.replay_rows_by_window_and_accept[width][accepted];
            }
        }
    }
};
pub fn noteStorage(comptime B: type, s: anytype) void {
    const r = s.frameRotation() orelse return;
    const m = r.metrics orelse return;
    const width = @min(s.window, metric_window_limit);
    const projection_bytes = if (r.rotated) s.layout.gdnProjectionBytes(s.c, s.window, r.rollback_window) catch 0 else 0;
    const recurrent_allocated = B.allocationBytes(if (r.recurrent_frames != null) 2 * r.recurrent_bytes else 0) catch 0;
    const recurrent_payload = s.layout.recurrentPayloadBytes() catch 0;
    const recurrent_baseline = std.math.mul(usize, s.window + 2, recurrent_payload) catch 0;
    const recurrent_in_state = if (r.rotated) 0 else recurrent_payload;
    const nonrecurrent_state_bytes = s.layout.state_bytes -| recurrent_in_state;
    const nonrecurrent_frames = std.math.mul(usize, s.window + 2, nonrecurrent_state_bytes) catch 0;
    m.rollback_reserved_projection_bytes = B.allocationBytes(projection_bytes) catch 0;
    m.rollback_resident_projection_bytes = if (r.rollback_projections != null) B.allocationBytes(projection_bytes) catch 0 else 0;
    m.baseline_recurrent_frame_bytes = @intCast(recurrent_baseline);
    m.split_candidate_storage_bytes = recurrent_allocated;
    m.nonrecurrent_rollback_frame_bytes = @intCast(nonrecurrent_frames);
    m.device_allocated_bytes = r.allocated_device_bytes;
    m.device_reserved_bytes = r.reserved_device_bytes;
    m.diagnostic_allocated_bytes = r.diagnostic_device_bytes;
    m.diagnostic_host_allocated_bytes = r.diagnostic_host_bytes;
    m.allocated_high_water_by_window[width] = @max(m.allocated_high_water_by_window[width], r.allocated_device_bytes);
    m.reserved_high_water_by_window[width] = @max(m.reserved_high_water_by_window[width], r.reserved_device_bytes);
    m.diagnostic_high_water_by_window[width] = @max(m.diagnostic_high_water_by_window[width], r.diagnostic_device_bytes);
}
