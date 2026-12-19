//! Copy-on-write DFlash2 snapshot splice helpers (`emptyAt` and GPU-private `clone`).
const std = @import("std");
const mtl = @import("metal");
const w = @import("dflash2_weights.zig");
const ds = @import("dflash2_state.zig");

/// Empty sliding window anchored at `at` so DFlash2 re-warms at exact `pos % ring_size` after a splice.
pub fn emptyAt(at: u64) ds.Snap {
    return .{ .buf = null, .from = at, .end = at, .bytes_held = 0, .tail_off = null };
}

/// Copy-on-write GPU clone for 0-length hole splices (100% bit-exact parity).
pub fn clone(device: mtl.Device, queue: mtl.Queue, src: *const ds.Snap) !ds.Snap {
    if (src.freed or src.from > src.end or src.end > ds.max_context) return error.DFlash2SnapshotGeometry;
    if (src.bytes_held == 0) {
        return .{ .buf = null, .from = src.from, .end = src.end, .bytes_held = 0, .tail_off = null };
    }
    const src_buf = src.buf orelse return error.DFlash2SnapshotGeometry;
    const size: usize = @intCast(src.bytes_held);
    if (src_buf.length() < size) return error.DFlash2SnapshotGeometry;
    const dst_buf = try device.buffer(size, mtl.ResourceOptions.private);
    errdefer dst_buf.deinit();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.blit();
    e.copy(src_buf, 0, dst_buf, 0, size);
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("inkling2_loop DFlash2 snapshot clone: {s}", .{msg});
        return error.GpuFailed;
    }
    return .{ .buf = dst_buf, .from = src.from, .end = src.end, .bytes_held = src.bytes_held, .tail_off = src.tail_off };
}

fn copyRingSpan(queue: mtl.Queue, ring: mtl.Buffer, flat: mtl.Buffer, flat_off: usize, start: u64, rows: usize, to_ring: bool) !void {
    const slot: usize = @intCast(start % w.ring_size);
    const first = @min(rows, w.ring_size - slot);
    const second = rows - first;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.blit();
    if (to_ring) {
        e.copy(flat, flat_off, ring, slot * ds.row_bytes, first * ds.row_bytes);
        if (second > 0) e.copy(flat, flat_off + first * ds.row_bytes, ring, 0, second * ds.row_bytes);
    } else {
        e.copy(ring, slot * ds.row_bytes, flat, flat_off, first * ds.row_bytes);
        if (second > 0) e.copy(ring, 0, flat, flat_off + first * ds.row_bytes, second * ds.row_bytes);
    }
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
}

test "DFlash2 splice helpers: emptyAt resets cleanly and clone produces bit-exact GPU copy" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    var lane = try ds.Lane.init(device);
    defer lane.deinit();

    var empty = emptyAt(4125);
    defer empty.free();
    try std.testing.expectEqual(@as(u64, 4125), empty.from);
    try std.testing.expectEqual(@as(u64, 4125), empty.end);
    try std.testing.expectEqual(@as(u64, 0), empty.bytes_held);
    try ds.Snap.restore(&lane, queue, &empty);
    try std.testing.expectEqual(@as(u64, 4125), lane.from);
    try std.testing.expectEqual(@as(u64, 4125), lane.end);
    lane.from = 0;
    lane.end = 0;

    const rows: usize = 32;
    const start_pos: u64 = 2160; // wraps across ring_size = 2176
    const total_bytes = rows * ds.layer_row_bytes;
    const want = try device.buffer(total_bytes, mtl.ResourceOptions.shared);
    defer want.deinit();
    const got = try device.buffer(total_bytes, mtl.ResourceOptions.shared);
    defer got.deinit();
    var prng = std.Random.DefaultPrng.init(109);
    prng.random().bytes(want.slice(u8, total_bytes));
    var off: usize = 0;
    for (0..w.layers_n) |i| {
        try copyRingSpan(queue, lane.k[i], want, off, start_pos, rows, true);
        off += rows * ds.row_bytes;
        try copyRingSpan(queue, lane.v[i], want, off, start_pos, rows, true);
        off += rows * ds.row_bytes;
    }
    lane.from = start_pos;
    lane.end = start_pos + rows;
    var orig = try ds.Snap.save(device, queue, &lane, null);
    defer orig.free();
    var cloned = try clone(device, queue, &orig);
    defer cloned.free();
    try std.testing.expect(cloned.buf.?.id != orig.buf.?.id);
    try std.testing.expectEqual(orig.from, cloned.from);
    try std.testing.expectEqual(orig.end, cloned.end);
    try std.testing.expectEqual(orig.bytes_held, cloned.bytes_held);

    var lane2 = try ds.Lane.init(device);
    defer lane2.deinit();
    try ds.Snap.restore(&lane2, queue, &cloned);
    off = 0;
    for (0..w.layers_n) |i| {
        try copyRingSpan(queue, lane2.k[i], got, off, start_pos, rows, false);
        off += rows * ds.row_bytes;
        try copyRingSpan(queue, lane2.v[i], got, off, start_pos, rows, false);
        off += rows * ds.row_bytes;
    }
    try std.testing.expectEqualSlices(u8, want.slice(u8, total_bytes), got.slice(u8, total_bytes));
}
