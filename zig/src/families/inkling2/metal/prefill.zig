//! Prompt filling with main's image and snapshot handling, and text chunks that yield between calls.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const img = @import("images.zig");
const SavedSnap = @import("drafter_snap.zig").Saved;

pub fn feed(self: anytype, cache: *st.Cache, ids: []const u32, stream: ?*lanes.Stream, pictures: ?*img.Rows) !void {
    // TF_INKLING2_PREFILL_CHUNKS=1 keeps main's queued chunks with stable inputs, as it is on main.
    if (self.prefill_chunks) return @import("prefill_feed.zig").feed(self, cache, ids, stream, pictures);
    var at: usize = 0;
    while (at < ids.len) at += try feedChunk(self, cache, ids[at..], stream, pictures, 0);
}

pub fn feedChunk(self: anytype, cache: *st.Cache, ids: []const u32, stream: ?*lanes.Stream, pictures: ?*img.Rows, cap: u32) !usize {
    const base = cache.len;
    if (stream) |sm| std.debug.assert(sm.prompt().len >= base + ids.len);
    var end: usize = @min(ids.len, if (cap > 0) @min(self.prefill_rows, cap) else self.prefill_rows);
    if (stream) |sm| {
        if (sm.isCancelled()) return error.Cancelled;
        for (sm.chunks) |x| if (x > base and x < base + end) {
            end = x - base;
        };
        for (sm.reuse.marks) |x| if (x > base and x < base + end) {
            end = x - base;
        };
    }
    const s = if (end > st.batch_rows) &self.prompt else &self.scratch;
    if (s == &self.scratch) _ = self.nextVerifyGeneration();
    const capture = self.prepared and stream != null;
    if (capture) _ = self.nextTapGeneration();
    const taps: ?st.Ref = if (capture) .{ .buf = s.taps.? } else null;
    const rows_of: []const fwd.ImageRows = if (pictures) |p| p.chunk(base, base + end) else &.{};
    try fwd.run(self.model, s, cache, ids[0..end], .{ .taps = taps, .images = rows_of, .prompt = true });
    if (capture) {
        const rows = end;
        if (self.sink) |k| try k.take(k.ptr, stream.?, .{
            .buffer = @intFromPtr(s.taps.?.id),
            .offset = 0,
            .rows = @intCast(rows),
            .row_bytes = @intCast(st.feature_row_bytes),
            .space = .device,
            .dtype = .bf16,
        }, @intCast(cache.len)) else {
            cache.fill_tap = .{ .buf = s.taps, .start = @intCast(base), .rows = end, .gen = self.tap_gen };
        }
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
    cache.len += end;
    if (stream) |sm| {
        lanes.prefill_widths.completed(self.gpa, sm, end);
        sm.fill_at.store(@intCast(cache.len), .monotonic);
        if (std.mem.indexOfScalar(u32, sm.reuse.marks, @intCast(cache.len)) != null) if (sm.reuse.hook) |k| k.at(k.ptr, sm, @intCast(cache.len));
    }
    return end;
}

pub fn opening(self: anytype, stream: *lanes.Stream) !*st.Cache {
    try self.ring.drain();
    const ids = stream.prompt();
    if (ids.len == 0 or ids.len + stream.max_new > self.options.capacity or self.caches.contains(stream)) return error.InvalidInklingPrompt;
    const min_cap = ids.len + stream.max_new;
    const padded = @min(@as(usize, 1048576), min_cap + st.window_rows);
    const cap = if (self.held + st.cacheBytes(padded) <= self.options.budget) padded else min_cap;
    const need = st.cacheBytes(cap);
    if (self.held + need > self.options.budget) {
        std.log.warn("inkling2_loop: a stream needs {d:.1} GiB of state; {d:.1} of {d:.1} GiB are held", .{ gib(need), gib(self.held), gib(self.options.budget) });
        return error.InklingStateFull;
    }
    self.held += need;
    errdefer self.held -= need;
    if (self.room) |r| r.fit(r.ctx, self.options.budget - self.held, stream.reuse.saved, ids);
    const cache = try self.createCache(cap);
    errdefer self.gpa.destroy(cache);
    errdefer cache.deinit();
    try self.caches.put(self.gpa, stream, cache);
    errdefer _ = self.caches.remove(stream);
    stream.cached = 0;
    if (stream.reuse.saved) |saved| {
        const snap: *const SavedSnap = @ptrCast(@alignCast(saved));
        if (snap.target.at < ids.len) {
            if (self.restoreSnap(cache, stream, snap)) {
                stream.cached = @intCast(snap.target.at);
            } else |_| {
                cache.len = 0;
                if (self.drafter) |d| d.resetLane(stream);
                stream.reuse_failed = true;
            }
        } else stream.reuse_failed = true;
    }
    return cache;
}

pub fn drop(self: anytype, stream: *lanes.Stream) void {
    if (self.drafter) |d| d.releasePreopened(stream);
    const entry = self.caches.fetchRemove(stream) orelse return;
    self.held -= st.cacheBytes(entry.value.capacity);
    entry.value.deinit();
    self.gpa.destroy(entry.value);
}

pub fn whole(self: anytype, stream: *lanes.Stream) !void {
    const cache = try opening(self, stream);
    errdefer drop(self, stream);
    var pictures = try img.Rows.init(self.gpa, self.options.images, stream, cache.len);
    defer pictures.deinit();
    try feed(self, cache, stream.prompt()[cache.len..], stream, &pictures);
}

pub fn step(self: anytype, stream: *lanes.Stream, max_rows: u32) !bool {
    if (stream.images.len > 0) {
        try whole(self, stream);
        return true;
    }
    try self.ring.drain();
    const cache = self.caches.get(stream) orelse try opening(self, stream);
    errdefer drop(self, stream);
    const ids = stream.prompt();
    // Beside other streams a chunk is at most 256 rows, so their rounds wait no longer than a short chunk.
    const busy: u32 = if (self.caches.count() > 1) 256 else 0;
    const cap = if (max_rows > 0 and busy > 0) @min(max_rows, busy) else @max(max_rows, busy);
    _ = try feedChunk(self, cache, ids[cache.len..], stream, null, cap);
    return cache.len == ids.len;
}

fn gib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024 * 1024);
}
