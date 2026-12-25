//! Frame allocation, release and recovery of idle streams.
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
    s.base_flags = .{};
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

pub fn openRotated(comptime S: type, comptime B: type, a: std.mem.Allocator, backend: *B, c: *const @import("config.zig").Config, layout: @import("state_layout.zig").Layout, window: usize, rollback_window: usize, budget: u64, metrics_enabled: bool) !S {
    if (layout.capacity == 0 or layout.capacity > c.context or layout.count == 0 or layout.count > cfg.max_layers) return error.Qwen4StateCapacity;
    if (rollback_window > window) return error.Qwen4Window;
    _ = try layout.rotatedDeviceBytes(c, window, rollback_window);
    const n = try layout.frameBytes(window);
    const recurrent_bytes = try layout.recurrentPayloadBytes();
    const recurrent_n = try std.math.mul(usize, 2, recurrent_bytes);
    const projection_n = try layout.gdnProjectionBytes(c, window, rollback_window);
    var reserved_n: u64 = try B.allocationBytes(n);
    if (recurrent_n != 0) reserved_n = try std.math.add(u64, reserved_n, try B.allocationBytes(recurrent_n));
    if (projection_n != 0) reserved_n = try std.math.add(u64, reserved_n, try B.allocationBytes(projection_n));
    if (reserved_n > budget) return error.Qwen4StateBudget;
    var allocated_n: u64 = try B.allocationBytes(n);
    if (recurrent_n != 0) allocated_n = try std.math.add(u64, allocated_n, try B.allocationBytes(recurrent_n));
    const tokens = try a.alloc(u32, layout.capacity);
    errdefer a.free(tokens);
    const buffer = try backend.allocate(n);
    errdefer backend.release(buffer);
    const recurrent_frames: ?B.Buffer = if (recurrent_n != 0) try backend.allocate(recurrent_n) else null;
    errdefer if (recurrent_frames) |frames| backend.release(frames);
    var state: S = .{
        .a = a,
        .backend = backend,
        .c = c,
        .layout = layout,
        .buffer = buffer,
        .tokens = tokens,
        .window = window,
        .bytes = n,
    };
    try attach(&state, .{
        .recurrent_frames = recurrent_frames,
        .recurrent_bytes = recurrent_bytes,
        .rollback_window = rollback_window,
        .rotated = true,
        .allocated_device_bytes = allocated_n,
        .reserved_device_bytes = reserved_n,
    }, metrics_enabled);
    @import("frame_rotation_metrics.zig").noteStorage(B, &state);
    return state;
}

pub fn attach(s: anytype, initial: @TypeOf(s.*).FrameRotationState, metrics_enabled: bool) !void {
    const owner = try s.a.create(@TypeOf(initial));
    errdefer s.a.destroy(owner);
    owner.* = initial;
    if (metrics_enabled) {
        const counters = try s.a.create(@TypeOf(s.*).RotationMetrics);
        errdefer s.a.destroy(counters);
        counters.* = .{};
        owner.metrics = counters;
        owner.diagnostic_host_bytes = @sizeOf(@TypeOf(s.*).RotationMetrics);
    }
    s.vision = .{ .frame_rotation = owner };
}
