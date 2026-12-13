//! Prompt chunks retain original cuts, feature callbacks and cache publication boundaries.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const img = @import("images.zig");
const chunks = @import("prefill_chunks.zig");

pub fn feed(self: anytype, cache: *st.Cache, ids: []const u32, stream: ?*lanes.Stream, pictures: ?*img.Rows) !void {
    var batch: chunks.Batch(mtl, st.Scratch) = .{ .gpa = self.gpa };
    defer batch.deinit();
    const enabled = self.prefill_chunks;
    const base = cache.len;
    var at: usize = 0;
    while (at < ids.len) {
        var end = @min(ids.len, at + self.prefill_rows);
        if (stream) |sm| {
            if (sm.isCancelled()) return error.Cancelled;
            for (sm.chunks) |x| if (x > base + at and x < base + end) {
                end = x - base;
            };
            for (sm.reuse.marks) |x| if (x > base + at and x < base + end) {
                end = x - base;
            };
        }
        const s = if (end - at > st.batch_rows) &self.prompt else &self.scratch;
        if (s == &self.scratch) _ = self.nextVerifyGeneration();
        const capture = self.prepared and stream != null;
        if (capture) _ = self.nextTapGeneration();
        const taps: ?st.Ref = if (capture) .{ .buf = s.taps.? } else null;
        const rows_of: []const fwd.ImageRows = if (pictures) |p| p.chunk(base + at, base + end) else &.{};
        const hook = if (stream) |sm| std.mem.indexOfScalar(u32, sm.reuse.marks, @intCast(base + end)) != null and sm.reuse.hook != null else false;
        if (enabled) {
            const entry = try batch.prepare(self.model.device, s);
            try fwd.run(self.model, &entry.scratch, cache, ids[at..end], .{ .taps = taps, .images = rows_of, .logits = chunks.needsLogits(end == ids.len, false, false), .flight = &entry.pieces });
            batch.submitted(entry);
            if (chunks.needsRead(end == ids.len, capture and self.sink != null, hook)) try batch.drain();
        } else try fwd.run(self.model, s, cache, ids[at..end], .{ .taps = taps, .images = rows_of });
        if (capture) {
            const rows = end - at;
            try recordCapturedTap(self, cache, stream.?, s.taps.?, rows);
            if (base + end == stream.?.prompt().len) {
                if (cache.last_tap == null) {
                    cache.last_tap = try self.model.device.buffer(st.feature_row_bytes, mtl.ResourceOptions.shared);
                    if (cache.follow) |f| f.join(f.ctx, cache.last_tap.?);
                }
                const bytes = s.taps.?.slice(u8, rows * st.feature_row_bytes);
                @memcpy(cache.last_tap.?.slice(u8, st.feature_row_bytes), bytes[(rows - 1) * st.feature_row_bytes ..][0..st.feature_row_bytes]);
                cache.tap = .{ .buf = cache.last_tap, .start = @intCast(cache.len + rows - 1), .rows = 1 };
            }
        }
        cache.len += end - at;
        if (stream) |sm| lanes.prefill_widths.completed(self.gpa, sm, end - at);
        at = end;
        if (stream) |sm| if (std.mem.indexOfScalar(u32, sm.reuse.marks, @intCast(cache.len)) != null) if (sm.reuse.hook) |k| k.at(k.ptr, sm, @intCast(cache.len));
    }
    try batch.drain();
}

fn recordCapturedTap(self: anytype, cache: *st.Cache, stream: *lanes.Stream, tap_buf: mtl.Buffer, rows: usize) !void {
    if (self.sink) |k| try k.take(k.ptr, stream, .{
        .buffer = @intFromPtr(tap_buf.id),
        .offset = 0,
        .rows = @intCast(rows),
        .row_bytes = @intCast(st.feature_row_bytes),
        .space = .device,
        .dtype = .bf16,
    }, @intCast(cache.len)) else {
        cache.fill_tap = .{ .buf = tap_buf, .start = @intCast(cache.len), .rows = rows, .gen = self.tap_gen };
    }
}

test "prefill_feed records cache.fill_tap when no feature sink is attached" {
    const SinkCtx = struct {
        calls: usize = 0,
        last_rows: u32 = 0,
        last_start: u64 = 0,
        fn take(ptr: *anyopaque, _: *lanes.Stream, f: lanes.backend.Features, start: u64) anyerror!void {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            c.calls += 1;
            c.last_rows = f.rows;
            c.last_start = start;
        }
    };
    const FakeMetal = struct {
        sink: ?lanes.backend.FeatureSink = null,
        tap_gen: u64 = 9,
    };
    var cache: st.Cache = undefined;
    cache.len = 32;
    cache.fill_tap = .{};
    const tap_buf: mtl.Buffer = .{ .id = @ptrFromInt(0x1000) };
    const ids = [_]u32{ 1, 2 };
    var stream = try lanes.Stream.init(std.testing.allocator, .{ .id = "pf-tap", .prompt = &ids, .max_new = 4 });
    defer stream.deinit(std.testing.allocator);

    var no_sink: FakeMetal = .{};
    try recordCapturedTap(&no_sink, &cache, &stream, tap_buf, 16);
    try std.testing.expect(cache.fill_tap.buf != null);
    try std.testing.expectEqual(tap_buf.id, cache.fill_tap.buf.?.id);
    try std.testing.expectEqual(@as(u64, 32), cache.fill_tap.start);
    try std.testing.expectEqual(@as(usize, 16), cache.fill_tap.rows);
    try std.testing.expectEqual(@as(?u64, 9), cache.fill_tap.gen);

    cache.fill_tap = .{};
    var sink_ctx: SinkCtx = .{};
    var with_sink: FakeMetal = .{ .sink = .{ .ptr = &sink_ctx, .take = SinkCtx.take }, .tap_gen = 11 };
    try recordCapturedTap(&with_sink, &cache, &stream, tap_buf, 16);
    try std.testing.expectEqual(@as(usize, 1), sink_ctx.calls);
    try std.testing.expectEqual(@as(u32, 16), sink_ctx.last_rows);
    try std.testing.expectEqual(@as(u64, 32), sink_ctx.last_start);
    try std.testing.expect(cache.fill_tap.buf == null);
}
