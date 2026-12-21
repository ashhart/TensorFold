//! Release and restore idle frame storage while retaining the stream's layout and counters.
const std = @import("std");
const metrics = @import("frame_rotation_metrics.zig");

pub fn release(comptime B: type, s: anytype) void {
    if (s.isReleased()) return;
    s.backend.release(s.buffer);
    if (s.frameRotation()) |r| {
        if (r.recurrent_frames) |frames| s.backend.release(frames);
        if (r.rollback_projections) |projections| s.backend.release(projections);
        if (r.trace_recurrent) |trace| s.backend.release(trace);
        r.recurrent_frames = null;
        r.rollback_projections = null;
        r.trace_recurrent = null;
        r.trace_stride = 0;
        r.trace_rows = 0;
        r.diagnostic_device_bytes = 0;
        r.allocated_device_bytes = 0;
        r.recurrent_commit = null;
    }
    s.a.free(s.tokens);
    s.buffer = undefined;
    s.tokens = &.{};
    s.pos = 0;
    s.base_pos = 0;
    s.rows = 0;
    s.phase = .released;
    s.base_valid = false;
    s.setVision(null);
    metrics.noteStorage(B, s);
}

pub fn restore(comptime B: type, s: anytype) !void {
    if (!s.isReleased()) return;
    const r = s.frameRotation();
    const recurrent_bytes = if (r) |owner| try std.math.mul(usize, 2, owner.recurrent_bytes) else 0;
    const allocated = try std.math.add(u64, try B.allocationBytes(s.bytes), try B.allocationBytes(recurrent_bytes));
    const tokens = try s.a.alloc(u32, s.layout.capacity);
    errdefer s.a.free(tokens);
    const buffer = try s.backend.allocate(s.bytes);
    errdefer s.backend.release(buffer);
    const recurrent: ?B.Buffer = if (recurrent_bytes == 0) null else try s.backend.allocate(recurrent_bytes);
    if (r) |owner| {
        owner.recurrent_frames = recurrent;
        owner.allocated_device_bytes = allocated;
    }
    s.tokens = tokens;
    s.buffer = buffer;
    s.phase = .empty;
    metrics.noteStorage(B, s);
}
