//! Snapshot the committed window, never the transient proposal carry.
const std = @import("std");
const mtl = @import("metal");
const st = @import("state.zig");
const batch = @import("semiar_batch.zig");
const buffers = @import("semiar_buffers.zig");
const c = @import("../semiar_config.zig");
const encode = @import("semiar_encode.zig");
const snapshot = @import("semiar_snapshot.zig");

/// One row of target taps a snapshot holds: a last prompt row the stream has not committed yet.
pub const Tail = struct { buf: mtl.Buffer, off: usize };

comptime {
    if (st.feature_row_bytes != batch.tap_bytes) @compileError("the Semi-AR final tap is one target feature row");
}

/// Reserve a context window and room for one unabsorbed final tap.
pub fn bytes(at: usize) u64 {
    const plan = snapshot.Snap.init(@intCast(@min(at, c.window_size)), 0, true) catch unreachable;
    return plan.bytes();
}

/// The optional final tap must still belong to this generation.
pub fn resolveTailTap(tap: st.Tap, at_pos: u32, lane_end: u64, tap_gen: u64) error{ SemiARSnapshotStep, StaleInkling2Taps }!?Tail {
    if (lane_end == at_pos) return null;
    if (lane_end + 1 != at_pos) return error.SemiARSnapshotStep;
    const buf = tap.buf orelse return error.SemiARSnapshotStep;
    if (tap.gen) |g| if (g != tap_gen) return error.StaleInkling2Taps;
    if (lane_end < tap.start) return error.SemiARSnapshotStep;
    const before = std.math.cast(usize, lane_end - tap.start) orelse return error.SemiARSnapshotStep;
    if (before >= tap.rows) return error.SemiARSnapshotStep;
    const off = std.math.add(usize, tap.off, before * batch.tap_bytes) catch return error.SemiARSnapshotStep;
    const end = std.math.add(usize, off, batch.tap_bytes) catch return error.SemiARSnapshotStep;
    if (end > buf.length()) return error.SemiARSnapshotStep;
    return .{ .buf = buf, .off = off };
}

/// A stream's saved context: the rows its window held, and one final tap when its frontier is a row ahead of them.
pub const Snap = struct {
    buf: ?mtl.Buffer = null,
    plan: snapshot.Snap,
    held: u64 = 0,
    freed: bool = false,
    follow: ?mtl.ResidencySet.Follow = null,

    pub fn free(s: *Snap) void {
        if (s.freed) return;
        s.setResident(null);
        if (s.buf) |b| b.deinit();
        s.buf = null;
        s.freed = true;
    }

    pub fn deinit(s: *Snap) void {
        s.free();
    }

    pub fn setResident(s: *Snap, hook: ?mtl.ResidencySet.Follow) void {
        if (s.freed) return;
        const b = s.buf orelse return;
        if (s.follow) |f| f.leave(f.ctx, b);
        s.follow = hook;
        if (hook) |f| f.join(f.ctx, b);
    }

    /// Copies the context `lane` holds out, with its final tap when the stream's frontier is a row behind a mark.
    pub fn save(device: mtl.Device, queue: mtl.Queue, lane: *const buffers.Lane, tail: ?Tail) !Snap {
        const plan = snapshot.Snap.init(lane.end, lane.from, tail != null) catch return error.SemiARSnapshotGeometry;
        if (tail) |t| {
            const end = std.math.add(usize, t.off, batch.tap_bytes) catch return error.SemiARSnapshotGeometry;
            if (end > t.buf.length()) return error.SemiARSnapshotGeometry;
        }
        if (plan.bytes() == 0) return .{ .plan = plan };
        const buf = try device.buffer(plan.bytes(), mtl.ResourceOptions.private);
        errdefer buf.deinit();
        var spans: [snapshot.max_spans]snapshot.Span = undefined;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const context = lane.ref(.ring);
        const cb = queue.commandBuffer();
        const e = cb.blit();
        for (plan.spans(&spans)) |span| e.copy(context.buf, context.off + span.context, buf, span.snapshot, span.bytes);
        if (tail) |t| e.copy(t.buf, t.off, buf, plan.tailOffset().?, batch.tap_bytes);
        e.end();
        cb.commit();
        try buffers.checked(cb, "snapshot save");
        return .{ .buf = buf, .plan = plan, .held = plan.bytes() };
    }

    /// Copies a saved context back into a stream's empty lane, then commits the final tap it holds.
    pub fn restore(ctx: *const encode.Context, s: *const buffers.Scratch, lane: *buffers.Lane, snap: *const Snap) !void {
        if (snap.freed or lane.end != 0 or lane.from != 0) return error.SemiARSnapshotGeometry;
        const need = snap.plan.bytes();
        if (need == 0) return;
        const buf = snap.buf orelse return error.SemiARSnapshotGeometry;
        if (buf.length() < need or snap.held < need) return error.SemiARSnapshotGeometry;
        var spans: [snapshot.max_spans]snapshot.Span = undefined;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const context = lane.ref(.ring);
        const cb = ctx.queue.commandBuffer();
        const blit = cb.blit();
        for (snap.plan.spans(&spans)) |span| blit.copy(buf, span.snapshot, context.buf, context.off + span.context, span.bytes);
        blit.end();
        cb.commit();
        try buffers.checked(cb, "snapshot restore");
        if (!snap.plan.tail) {
            lane.end = snap.plan.end;
            lane.from = snap.plan.from;
            return;
        }
        const tap: buffers.Ref = .{ .buf = buf, .off = snap.plan.tailOffset().? };
        lane.end = snap.plan.end;
        lane.from = snap.plan.from;
        try @import("semiar_ingest.zig").commit(ctx, s, lane, tap, 1);
    }
};

test "Semi-AR snapshot: a saved BF16 context bounds what admission charges, and refuses a step it cannot hold" {
    const t = std.testing;
    const storage = @import("semiar_storage.zig");
    for ([_]usize{ 0, 1, 63, 1024, 2047, 2048, 4096 }) |at| {
        const rows: usize = @min(at, c.window_size);
        const want: u64 = @as(u64, storage.bf16ContextBytes(rows)) + batch.tap_bytes;
        try t.expectEqual(want, bytes(at));
    }
    try t.expectEqual(@as(u64, storage.bf16ContextBytes(c.window_size)) + batch.tap_bytes, bytes(4096));
    try t.expectError(error.SemiARSnapshotWindow, snapshot.Snap.init(4096, 0, false));
}
