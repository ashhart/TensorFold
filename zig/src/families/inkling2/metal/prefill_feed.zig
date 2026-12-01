//! Prompt chunks retain original cuts, feature callbacks and cache publication boundaries.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const img = @import("images.zig");
const chunks = @import("prefill_chunks.zig");

pub fn feed(self: anytype, cache: *st.Cache, ids: []const u32, stream: ?*lanes.Stream, pictures: ?*img.Rows) !void {
    try self.settleCommit();
    try cache.ensureUsable();
    var batch: chunks.Batch(mtl, st.Scratch) = .{ .gpa = self.gpa };
    defer batch.deinit();
    const enabled = self.prefill_chunks;
    const base = cache.len;
    var at: usize = 0;
    while (at < ids.len) {
        var end = @min(ids.len, at + st.prompt_rows);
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
            if (self.sink) |k| try k.take(k.ptr, stream.?, .{
                .buffer = @intFromPtr(s.taps.?.id),
                .offset = 0,
                .rows = @intCast(rows),
                .row_bytes = @intCast(st.feature_row_bytes),
                .space = .device,
                .dtype = .bf16,
            }, @intCast(cache.len));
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
