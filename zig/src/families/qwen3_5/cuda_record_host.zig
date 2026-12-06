//! --record's host readback for Qwen's tap ring: the lens layers copied out of a stream's device rows.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const be = lanes.backend;
const prefill = @import("cuda_prefill.zig");
const mtp_state = @import("cuda_native_mtp_state.zig");

/// The drafter's taps arrive first (Drafted.init); a later, different list is the recorder's lens.
pub fn prepare(self: anytype, taps: []const u32) !void {
    const current = self.e.taps[0..self.e.n_taps];
    if (taps.len == 0) {
        if (self.e.n_taps == 0) return;
        if (self.caches.count() != 0 or self.pool.items.len != 0) return error.TapsAfterStreams;
        return self.e.setTaps(taps);
    }
    if (std.mem.eql(u32, current, taps)) {
        self.record_taps = taps;
        if (self.record_requested) self.record_on = true;
        return;
    }
    if (self.caches.count() != 0 or self.pool.items.len != 0) return error.TapsAfterStreams;
    if (self.record_requested and current.len > 0 and (self.draft != null or self.mtp != null)) return error.RecordTapsDifferFromDrafter;
    try self.e.setTaps(taps);
    self.record_taps = taps;
    if (self.record_requested) self.record_on = true;
}

/// Rows [start, start + count) of a stream's tap ring (slot position % tapRows()), the newest tapRows() rows kept.
pub fn device(self: anytype, stream: *lanes.Stream, taps: []const u32, start: u64, count: u32) !be.Features {
    if (taps.len != self.e.n_taps) return error.TapsMismatch;
    const cache = try self.cacheOf(stream);
    const ring = cache.tap orelse return error.NoTaps;
    const row_bytes: usize = self.e.g.hidden * 2;
    if (self.fills.get(stream)) |fill| if (prefill.onlySkippedMtpPrefix(start, count, fill.mtp_tap_from))
        return .{ .buffer = ring.ptr, .offset = start, .rows = 0, .row_bytes = @intCast(self.e.n_taps * row_bytes), .space = .device, .dtype = .bf16 };
    // a long prompt asks for more rows than the ring keeps; the drafter reads only its window of the newest
    if (!holds(cache.written, start, count, self.e.tapRows())) return error.RowsNotHeld;
    const normalized = try mtp_state.normalizedFeaturesOrExpired(self.last_mtp_direct_expected, self.last_mtp_normed, self.mtp != null, stream, self.e.mtp_prompt.epoch, cache.written, start, count, self.e.x, row_bytes);
    return .{ .buffer = ring.ptr, .offset = start, .rows = count, .row_bytes = @intCast(self.e.n_taps * self.e.g.hidden * 2), .space = .device, .dtype = .bf16, .normalized = normalized };
}

/// The recorder's rows: the same ring, each requested tap copied to host in the lens's order.
pub fn features(self: anytype, stream: *lanes.Stream, taps: []const u32, start: u64, count: u32) !be.Features {
    if (!self.record_on or !std.mem.eql(u32, taps, self.record_taps)) return error.UnrecordedTaps;
    const cache = try self.cacheOf(stream);
    const ring = cache.tap orelse return error.NoTaps;
    const hidden = self.e.g.hidden;
    const row_bytes = rowBytes(taps.len, hidden);
    if (!holds(cache.written, start, count, self.e.tapRows())) return error.RowsNotHeld;
    const host = try ensureHost(self, @as(usize, count) * row_bytes);
    const rows = self.e.tapRows();
    for (taps, 0..) |tap, j| {
        const slot = std.mem.indexOfScalar(u32, self.e.taps[0..self.e.n_taps], tap) orelse return error.TapsMismatch;
        copyRing(self.e, host, ring.ptr, self.e.n_taps, rows, slot, start, count, j, taps.len, hidden * 2) catch return error.RecordCopyFailed;
    }
    if (count > 0) try self.e.stream.synchronize();
    return .{ .buffer = @intFromPtr(host.ptr), .offset = 0, .rows = count, .row_bytes = @intCast(row_bytes), .space = .host, .dtype = .bf16 };
}

/// A recorded row's bytes: every lens tap's hidden vector, BF16.
pub fn rowBytes(taps: usize, hidden: usize) usize {
    return taps * hidden * 2;
}

/// Whether a ring of `tap_rows` holds rows [start, start + count) without wrapping over old slots.
pub fn holds(written: u64, start: u64, count: u32, tap_rows: usize) bool {
    const held_from = written -| tap_rows;
    return start + count <= written and start >= held_from;
}

/// Where tap `tap` of `row` starts in a host readback laid out row-major.
pub fn hostOffset(row: usize, tap: usize, out_taps: usize, row_bytes: usize) usize {
    return (row * out_taps + tap) * row_bytes;
}

fn ensureHost(self: anytype, bytes: usize) ![]u8 {
    if (bytes == 0) return &.{};
    if (self.record_host.len < bytes) {
        if (self.record_host.len > 0) self.gpa.free(self.record_host);
        self.record_host = try self.gpa.alloc(u8, bytes);
    }
    return self.record_host[0..bytes];
}

/// One tap's rows from a stream's ring to `dst` rows, at `out_index` of `out_taps`; a ring wraps in spans.
fn copyRing(e: anytype, dst: []u8, ring: u64, union_taps: usize, tap_rows: usize, tap: usize, start: u64, count: u32, out_index: usize, out_taps: usize, row_bytes: usize) !void {
    var done: usize = 0;
    while (done < count) {
        const slot: usize = @intCast((start + done) % tap_rows);
        const n = @min(@as(usize, count) - done, tap_rows - slot);
        var copy: cuda.abi.Memcpy2D = .{
            .src = ring + @as(u64, @intCast((slot * union_taps + tap) * row_bytes)),
            .src_pitch = union_taps * row_bytes,
            .dst = 0,
            .dst_type = 1, // dst_host
            .dst_host = @ptrCast(dst.ptr + hostOffset(done, out_index, out_taps, row_bytes)),
            .dst_pitch = out_taps * row_bytes,
            .width = row_bytes,
            .height = n,
        };
        try e.d.check(e.d.api.cuMemcpy2DAsync_v2(&copy, e.stream.handle), "cuMemcpy2DAsync");
        done += n;
    }
}
