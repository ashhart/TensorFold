//! Unit and Metal snapshot tests for DFlash 2 scratch accounting and K/V state snapshots.
const std = @import("std");
const mtl = @import("metal");
const w = @import("dflash2_weights.zig");
const st = @import("state.zig");
const ds = @import("dflash2_state.zig");

const Lane = ds.Lane;
const Scratch = ds.Scratch;
const Snap = ds.Snap;
const Tail = ds.Tail;

test "DFlash2 1-stream Scratch clamps zero-sized taps buffer to 16 bytes and matches scratchBytes exactly" {
    const raw1 = ds.scratchSizes(1);
    var raw_sum: u64 = 0;
    var taps_idx: usize = 0;
    for (ds.scratch_fields, 0..) |name, i| {
        if (std.mem.eql(u8, name, "taps")) taps_idx = i;
        raw_sum += raw1[i];
    }
    try std.testing.expectEqual(@as(usize, 0), raw1[taps_idx]);
    try std.testing.expectEqual(raw_sum + ds.min_buffer_bytes, ds.scratchBytes(1));
    if (comptime @import("builtin").os.tag != .macos) return;
    const device = mtl.Device.init() catch return;
    defer device.deinit();
    var s1 = try Scratch.init(device, 1);
    defer s1.deinit();
    try std.testing.expectEqual(@as(usize, ds.min_buffer_bytes), s1.taps.length());
    try std.testing.expectEqual(ds.scratchBytes(1), s1.bytes());
    var s2 = try Scratch.init(device, 2);
    defer s2.deinit();
    try std.testing.expectEqual(ds.scratchSizes(2)[taps_idx], s2.taps.length());
    try std.testing.expectEqual(ds.scratchBytes(2), s2.bytes());
}

test "DFlash2 stream, scratch, and snapshot byte accounting fit fixed ring geometry" {
    try std.testing.expectEqual(@as(usize, 2176), w.ring_size);
    try std.testing.expectEqual(@as(u64, 5 * 2 * 2176 * 1024 * 2), ds.streamBytes());
    try std.testing.expect(ds.scratchBytes(1) > 0);
    try std.testing.expect(Snap.bytes(0) >= ds.exactSnapBytes(0, true));
    try std.testing.expect(Snap.bytes(64) >= ds.exactSnapBytes(64, false));
    try std.testing.expect(Snap.bytes(2048) >= ds.exactSnapBytes(2048, true));
    try std.testing.expect(Snap.bytes(4096) >= ds.exactSnapBytes(w.window_size, true));
    try std.testing.expectEqual(ds.exactSnapBytes(w.window_size, true), Snap.bytes(2048));
    try std.testing.expectEqual(Snap.bytes(2048), Snap.bytes(8192));
}

test "DFlash2 resolveTailTap preserves non-first-stream tap offset and validates generation and bounds" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    const buf = try device.buffer(6 * ds.tap_row_bytes, mtl.ResourceOptions.shared);
    defer buf.deinit();
    const shared_tap: st.Tap = .{ .buf = buf, .off = 2 * ds.tap_row_bytes, .start = 10, .rows = 3, .gen = 7 };
    try std.testing.expectEqual(@as(?Tail, null), try ds.resolveTailTap(shared_tap, 13, 13, 7));
    const tail = (try ds.resolveTailTap(shared_tap, 13, 12, 7)).?;
    try std.testing.expectEqual(buf.id, tail.buf.id);
    try std.testing.expectEqual(4 * ds.tap_row_bytes, tail.off);
    const stable_tap: st.Tap = .{ .buf = buf, .off = 2 * ds.tap_row_bytes, .start = 10, .rows = 3, .gen = null };
    try std.testing.expectEqual(4 * ds.tap_row_bytes, (try ds.resolveTailTap(stable_tap, 13, 12, 99)).?.off);
    try std.testing.expectError(error.StaleInkling2Taps, ds.resolveTailTap(shared_tap, 13, 12, 8));
    try std.testing.expectError(error.SnapshotOutOfStep, ds.resolveTailTap(shared_tap, 14, 13, 7));
    try std.testing.expectError(error.SnapshotOutOfStep, ds.resolveTailTap(shared_tap, 13, 11, 7));
    try std.testing.expectError(error.SnapshotOutOfStep, ds.resolveTailTap(shared_tap, 10, 9, 7));
    const truncated: st.Tap = .{ .buf = buf, .off = 5 * ds.tap_row_bytes + 1, .start = 10, .rows = 1, .gen = 7 };
    try std.testing.expectError(error.SnapshotOutOfStep, ds.resolveTailTap(truncated, 11, 10, 7));
}

fn blitCopy(queue: mtl.Queue, src: mtl.Buffer, src_off: usize, dst: mtl.Buffer, dst_off: usize, bytes: usize) !void {
    if (bytes == 0) return;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.blit();
    e.copy(src, src_off, dst, dst_off, bytes);
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
}

fn copyRingSpan(
    queue: mtl.Queue,
    ring_buf: mtl.Buffer,
    flat: mtl.Buffer,
    flat_off: usize,
    from: u64,
    rows: usize,
    to_ring: bool,
) !void {
    if (rows == 0) return;
    const start_slot: usize = @intCast(from % w.ring_size);
    const first_rows = @min(rows, w.ring_size - start_slot);
    const second_rows = rows - first_rows;
    const first_off = start_slot * ds.row_bytes;
    const first_bytes = first_rows * ds.row_bytes;
    const second_bytes = second_rows * ds.row_bytes;
    if (to_ring) {
        try blitCopy(queue, flat, flat_off, ring_buf, first_off, first_bytes);
        try blitCopy(queue, flat, flat_off + first_bytes, ring_buf, 0, second_bytes);
    } else {
        try blitCopy(queue, ring_buf, first_off, flat, flat_off, first_bytes);
        try blitCopy(queue, ring_buf, 0, flat, flat_off + first_bytes, second_bytes);
    }
}

test "DFlash2 snapshot preserves ring wrap-around, non-first-stream tail tap, and rejects active lanes" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    var from = try Lane.init(device);
    defer from.deinit();
    var to = try Lane.init(device);
    defer to.deinit();

    const start_pos: u64 = 2100;
    const end_pos: u64 = 2300;
    const rows: usize = @intCast(end_pos - start_pos);
    const total_bytes = rows * ds.layer_row_bytes;
    const want = try device.buffer(total_bytes, mtl.ResourceOptions.shared);
    defer want.deinit();
    const got = try device.buffer(total_bytes, mtl.ResourceOptions.shared);
    defer got.deinit();
    var prng = std.Random.DefaultPrng.init(31);
    prng.random().bytes(want.slice(u8, total_bytes));

    const dirty = try device.buffer(w.ring_size * ds.row_bytes, mtl.ResourceOptions.shared);
    defer dirty.deinit();
    @memset(dirty.slice(u8, w.ring_size * ds.row_bytes), 0xa5);
    for (0..w.layers_n) |i| {
        try blitCopy(queue, dirty, 0, from.k[i], 0, w.ring_size * ds.row_bytes);
        try blitCopy(queue, dirty, 0, from.v[i], 0, w.ring_size * ds.row_bytes);
        try blitCopy(queue, dirty, 0, to.k[i], 0, w.ring_size * ds.row_bytes);
        try blitCopy(queue, dirty, 0, to.v[i], 0, w.ring_size * ds.row_bytes);
    }
    var off: usize = 0;
    for (0..w.layers_n) |i| {
        try copyRingSpan(queue, from.k[i], want, off, start_pos, rows, true);
        off += rows * ds.row_bytes;
        try copyRingSpan(queue, from.v[i], want, off, start_pos, rows, true);
        off += rows * ds.row_bytes;
    }
    from.from = start_pos;
    from.end = end_pos;

    const taps = try device.buffer(5 * ds.tap_row_bytes, mtl.ResourceOptions.shared);
    defer taps.deinit();
    const tap_bytes = taps.slice(u8, 5 * ds.tap_row_bytes);
    prng.random().bytes(tap_bytes);
    const tail_off_src = 3 * ds.tap_row_bytes;
    try std.testing.expect(!std.mem.eql(u8, tap_bytes[0..ds.tap_row_bytes], tap_bytes[tail_off_src..][0..ds.tap_row_bytes]));

    var snap = try Snap.save(device, queue, &from, .{ .buf = taps, .off = tail_off_src });
    defer snap.free();
    try std.testing.expectEqual(start_pos, snap.from);
    try std.testing.expectEqual(end_pos, snap.end);
    try std.testing.expectEqual(ds.exactSnapBytes(rows, true), snap.bytes_held);
    try std.testing.expectEqual(@as(?usize, @intCast(total_bytes)), snap.tail_off);

    to.end = 17;
    try std.testing.expectError(error.DFlash2SnapshotGeometry, Snap.restore(&to, queue, &snap));
    ds.clearLane(&to);
    try Snap.restore(&to, queue, &snap);
    try std.testing.expectEqual(start_pos, to.from);
    try std.testing.expectEqual(end_pos, to.end);
    try std.testing.expectEqual(@as(u32, 0), to.held_len);

    off = 0;
    for (0..w.layers_n) |i| {
        try copyRingSpan(queue, to.k[i], got, off, start_pos, rows, false);
        off += rows * ds.row_bytes;
        try copyRingSpan(queue, to.v[i], got, off, start_pos, rows, false);
        off += rows * ds.row_bytes;
    }
    try std.testing.expectEqualSlices(u8, want.slice(u8, total_bytes), got.slice(u8, total_bytes));

    const got_tail = try device.buffer(ds.tap_row_bytes, mtl.ResourceOptions.shared);
    defer got_tail.deinit();
    try blitCopy(queue, snap.buf.?, snap.tail_off.?, got_tail, 0, ds.tap_row_bytes);
    try std.testing.expectEqualSlices(u8, tap_bytes[tail_off_src..][0..ds.tap_row_bytes], got_tail.slice(u8, ds.tap_row_bytes));
    try std.testing.expect(!std.mem.eql(u8, tap_bytes[0..ds.tap_row_bytes], got_tail.slice(u8, ds.tap_row_bytes)));
    try std.testing.expectError(error.DFlash2SnapshotGeometry, Snap.save(device, queue, &from, .{ .buf = taps, .off = 4 * ds.tap_row_bytes + 1 }));
}

test "DFlash2 snapshot clamps retention to window_size across wrap-around and validates geometry" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    var from = try Lane.init(device);
    defer from.deinit();
    var to = try Lane.init(device);
    defer to.deinit();

    from.from = 128;
    from.end = 128;
    var empty = try Snap.save(device, queue, &from, null);
    defer empty.free();
    try std.testing.expect(empty.buf == null);
    try std.testing.expectEqual(@as(u64, 0), empty.bytes_held);
    try Snap.restore(&to, queue, &empty);
    try std.testing.expectEqual(@as(u64, 128), to.from);
    try std.testing.expectEqual(@as(u64, 128), to.end);
    ds.clearLane(&to);

    const save_from: u64 = 2300 - w.window_size;
    const full_bytes = w.window_size * ds.layer_row_bytes;
    const want = try device.buffer(full_bytes, mtl.ResourceOptions.shared);
    defer want.deinit();
    const got = try device.buffer(full_bytes, mtl.ResourceOptions.shared);
    defer got.deinit();
    var prng = std.Random.DefaultPrng.init(77);
    prng.random().bytes(want.slice(u8, full_bytes));
    var off: usize = 0;
    for (0..w.layers_n) |i| {
        try copyRingSpan(queue, from.k[i], want, off, save_from, w.window_size, true);
        off += w.window_size * ds.row_bytes;
        try copyRingSpan(queue, from.v[i], want, off, save_from, w.window_size, true);
        off += w.window_size * ds.row_bytes;
    }
    from.from = 0;
    from.end = 2300;
    var snap = try Snap.save(device, queue, &from, null);
    defer snap.free();
    try std.testing.expectEqual(save_from, snap.from);
    try std.testing.expectEqual(@as(u64, 2300), snap.end);
    try std.testing.expectEqual(ds.exactSnapBytes(w.window_size, false), snap.bytes_held);
    try Snap.restore(&to, queue, &snap);
    try std.testing.expectEqual(save_from, to.from);
    try std.testing.expectEqual(@as(u64, 2300), to.end);
    off = 0;
    for (0..w.layers_n) |i| {
        try copyRingSpan(queue, to.k[i], got, off, save_from, w.window_size, false);
        off += w.window_size * ds.row_bytes;
        try copyRingSpan(queue, to.v[i], got, off, save_from, w.window_size, false);
        off += w.window_size * ds.row_bytes;
    }
    try std.testing.expectEqualSlices(u8, want.slice(u8, full_bytes), got.slice(u8, full_bytes));

    from.from = 500;
    from.end = 400;
    try std.testing.expectError(error.DFlash2SnapshotGeometry, Snap.save(device, queue, &from, null));
    from.from = 0;
    from.end = ds.max_context + 1;
    try std.testing.expectError(error.DFlash2SnapshotGeometry, Snap.save(device, queue, &from, null));
    ds.clearLane(&to);
    var bad = snap;
    bad.bytes_held -= 1;
    try std.testing.expectError(error.DFlash2SnapshotGeometry, Snap.restore(&to, queue, &bad));
    var bad_tail = snap;
    bad_tail.tail_off = 0;
    try std.testing.expectError(error.DFlash2SnapshotGeometry, Snap.restore(&to, queue, &bad_tail));
    var bad_end = snap;
    bad_end.from = ds.max_context;
    bad_end.end = ds.max_context + 1;
    try std.testing.expectError(error.DFlash2SnapshotGeometry, Snap.restore(&to, queue, &bad_end));
    snap.free();
    try std.testing.expectError(error.DFlash2SnapshotGeometry, Snap.restore(&to, queue, &snap));
}
