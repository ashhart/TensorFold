const cfg = @import("config.zig");
const metrics = @import("frame_rotation_metrics.zig");

pub fn State(comptime B: type, comptime Vision: type, comptime RecurrentCommit: type) type {
    return struct {
        recurrent_frames: ?B.Buffer = null,
        rollback_projections: ?B.Buffer = null,
        trace_recurrent: ?B.Buffer = null,
        trace_stride: usize = 0,
        recurrent_current_slot: usize = 0,
        recurrent_bytes: usize = 0,
        rollback_window: usize = 0,
        rotated: bool = false,
        allocated_device_bytes: u64 = 0,
        reserved_device_bytes: u64 = 0,
        diagnostic_device_bytes: u64 = 0,
        diagnostic_host_bytes: u64 = 0,
        trace_rows: usize = 0,
        generation: u64 = 0,
        recurrent_commit: ?RecurrentCommit = null,
        projection_generation: [cfg.max_layers]u64 = @splat(0),
        projection_valid_rows: [cfg.max_layers]usize = @splat(0),
        vision: ?Vision = null,
        metrics: ?*metrics.RotationMetrics = null,
    };
}
