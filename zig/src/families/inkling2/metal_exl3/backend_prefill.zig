//! Prefill, warmup, snapshot save/restore and verify-plan utilities for Inkling 2 Metal EXL3 backend.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const img = @import("../metal/images.zig");
const snapshot = @import("snapshot.zig");
const prefill_warm = @import("../prefill_warm.zig");
const prefill_steps = @import("prefill_steps.zig");
const be_base = @import("backend.zig");
const Metal = be_base.Metal;
const SavedSnap = be_base.SavedSnap;
const SlotReq = be_base.SlotReq;
const BatchPlan = be_base.BatchPlan;
const cast = Metal.cast;

pub fn feed(self: *Metal, cache: *st.Cache, ids: []const u32, stream: ?*lanes.Stream, pictures: ?*img.Rows) !void {
    cache.first_token = null;
    const base = cache.len;
    var at: usize = 0;
    var in_flight: [2]?mtl.CommandBuffer = .{ null, null };
    defer for (&in_flight) |*slot| if (slot.*) |cb| {
        cb.wait();
        cb.release();
        slot.* = null;
    };
    while (at < ids.len) {
        if (stream) |sm| if (sm.isCancelled()) return error.Cancelled;
        const marks: [2][]const u32 = if (stream) |sm| .{ sm.chunks, sm.reuse.marks } else .{ &.{}, &.{} };
        const end = prefill_steps.stepEnd(base, at, ids.len, self.prompt.rows, st.batch_rows, &marks);
        const rows = end - at;
        const s = if (rows > st.batch_rows) &self.prompt else &self.scratch;
        if (s.rows > st.batch_rows) {
            s.meta_bank ^= 1;
            const bank: usize = s.meta_bank;
            if (in_flight[bank]) |old| {
                in_flight[bank] = null;
                defer old.release();
                old.wait();
                if (old.failure()) |msg| {
                    std.log.err("inkling2_loop prefill chunk: {s}", .{msg});
                    return error.GpuFailed;
                }
            }
        }
        const warm_df2 = self.prefill_warm_drafter and self.drafter != null and self.drafter.? == .dflash2;
        const need_taps = if (warm_df2 and stream != null) blk: {
            const dc = &self.drafter.?.dflash2.config;
            break :blk prefill_warm.chunkNeedsTaps(base + end, stream.?.prompt().len, dc.window, dc.block);
        } else true;
        const capture = self.prepared and stream != null and need_taps;
        if (capture) _ = self.nextTapGeneration();
        const taps: ?st.Ref = if (capture) .{ .buf = s.taps.? } else null;
        const tap_from: usize = if (capture and warm_df2 and stream != null) blk: {
            const dc = &self.drafter.?.dflash2.config;
            const tail = prefill_warm.tailStart(stream.?.prompt().len, dc.window, dc.block);
            break :blk if (tail > base + at) @min(rows - 1, tail - (base + at)) else 0;
        } else 0;
        const is_last = end == ids.len;
        const has_mark = if (stream) |sm| std.mem.indexOfScalar(u32, sm.reuse.marks, @intCast(cache.len + rows)) != null else false;
        const need_logits = is_last or self.model.tail_hash;
        const async_chain = !is_last and !capture and !has_mark and !self.model.tail_hash and !(self.model.stage_ms and self.model.stage_ms_prefill) and rows > st.batch_rows;
        const rows_of: []const fwd.ImageRows = if (pictures) |p| p.chunk(base + at, base + end) else &.{};
        var next_cb: mtl.CommandBuffer = undefined;
        try fwd.run(self.model, s, cache, ids[at..end], .{
            .taps = taps,
            .tap_from = tap_from,
            .need_logits = need_logits,
            .flight = if (async_chain) &next_cb else null,
            .images = rows_of,
        });
        if (async_chain) in_flight[s.meta_bank] = next_cb;
        if (capture) {
            const tap_rows = rows - tap_from;
            if (self.sink) |k| try k.take(k.ptr, stream.?, .{
                .buffer = @intFromPtr(s.taps.?.id),
                .offset = 0,
                .rows = @intCast(tap_rows),
                .row_bytes = @intCast(st.feature_row_bytes),
                .space = .device,
                .dtype = .bf16,
            }, @intCast(cache.len + tap_from));
            if (!warm_df2 and base + end == stream.?.prompt().len) {
                if (cache.last_tap == null) {
                    cache.last_tap = try self.model.device.buffer(st.feature_row_bytes, mtl.ResourceOptions.shared);
                    if (cache.follow) |f| f.join(f.ctx, cache.last_tap.?);
                }
                const bytes = s.taps.?.slice(u8, tap_rows * st.feature_row_bytes);
                @memcpy(cache.last_tap.?.slice(u8, st.feature_row_bytes), bytes[(tap_rows - 1) * st.feature_row_bytes ..][0..st.feature_row_bytes]);
                cache.tap = .{ .buf = cache.last_tap, .start = @intCast(cache.len + rows - 1), .rows = 1 };
            }
        }
        cache.len += rows;
        if (stream) |sm| lanes.prefill_widths.completed(self.gpa, sm, rows);
        at = end;
        if (has_mark) if (stream) |sm| if (sm.reuse.hook) |k| k.at(k.ptr, sm, @intCast(cache.len));
    }
    for (&in_flight) |*slot| if (slot.*) |cb| {
        slot.* = null;
        defer cb.release();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("inkling2_loop prefill chunk: {s}", .{msg});
            return error.GpuFailed;
        }
    };
}

pub fn prefillFn(ptr: *anyopaque, stream: *lanes.Stream) !void {
    const self = cast(ptr);
    try self.drain();
    if (self.drafter) |dr| if (dr == .dflash2) try dr.dflash2.settleAll();
    const ids = stream.prompt();
    if (ids.len == 0 or ids.len + stream.max_new > self.options.capacity or self.caches.contains(stream)) return error.InvalidInklingPrompt;
    const need = st.cacheBytesForRing(ids.len + stream.max_new, self.model.weight_plan.n_visits, self.model.slidingRing());
    if (self.held + need > self.options.budget) {
        std.log.warn("inkling2_loop: a stream needs {d:.1} GiB of state; {d:.1} of {d:.1} GiB are held", .{ gib(need), gib(self.held), gib(self.options.budget) });
        return error.InklingStateFull;
    }
    self.held += need;
    errdefer self.held -= need;
    if (self.room) |r| r.fit(r.ctx, self.options.budget - self.held, stream.reuse.saved, ids);
    const cache = try self.createCache(ids.len + stream.max_new);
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
                cache.needs_conv_clear = true;
                if (self.drafter) |d| d.resetLane(stream);
                stream.reuse_failed = true;
            }
        } else stream.reuse_failed = true;
    }
    var pictures = try img.Rows.init(self.gpa, self.options.images, stream, cache.len);
    defer pictures.deinit();
    try self.feed(cache, ids[cache.len..], stream, &pictures);
}

pub fn restoreSnap(self: *Metal, cache: *st.Cache, stream: *lanes.Stream, snap: *const SavedSnap) !void {
    if (self.drafter) |d| try d.restoreSnap(stream, if (snap.dspark) |*ds| ds else null, snap.target.at);
    try snapshot.restore(cache, self.model.queue, &snap.target);
    cache.needs_conv_clear = false;
}

pub fn warm(self: *Metal) !void {
    try self.drain();
    var cache = try st.Cache.initForRing(self.model.device, self.prompt.rows + st.window_rows, &self.model.weight_plan, self.model.slidingRing());
    defer cache.deinit();
    var ids: [st.max_rows]u32 = undefined;
    for (ids[0..self.prompt.rows], 0..) |*t, i| t.* = @intCast(1000 + i * 37 % 20000);
    try self.feed(&cache, ids[0..self.prompt.rows], null, null);
    try fwd.run(self.model, &self.scratch, &cache, ids[0..st.window_rows], .{ .all = true });
    // A window of each width after that prompt, the second of two runs timed.
    for (1..st.window_rows + 1) |rows| {
        var ms: f64 = 0;
        for (0..2) |attempt| {
            const t0 = now();
            try fwd.run(self.model, &self.scratch, &cache, ids[0..rows], .{ .all = true });
            if (attempt == 1) ms = now() - t0;
        }
        self.costs[rows - 1] = .{ .width = @intCast(rows), .ms = ms };
    }
    self.timed = st.window_rows;
    self.shared_timed = 0;
    if (self.options.streams > 1) {
        var caches: [4]st.Cache = undefined;
        var made: usize = 0;
        defer for (caches[0..made]) |*c| c.deinit();
        for (&caches) |*c| {
            c.* = try st.Cache.initForRing(self.model.device, 64, &self.model.weight_plan, self.model.slidingRing());
            made += 1;
        }
        for (be_base.shared_widths) |rows| {
            if (rows > st.batch_rows) continue;
            const seg_rows = rows / 4;
            const segs = [_]fwd.Segment{
                .{ .cache = &caches[0], .rows = seg_rows },
                .{ .cache = &caches[1], .rows = seg_rows },
                .{ .cache = &caches[2], .rows = seg_rows },
                .{ .cache = &caches[3], .rows = seg_rows },
            };
            var ms: f64 = 0;
            for (0..2) |attempt| {
                for (&caches) |*c| c.len = 0;
                const t0 = now();
                try fwd.runShared(self.model, &self.scratch, &segs, ids[0..rows], .{ .all = true });
                if (attempt == 1) ms = now() - t0;
            }
            self.shared[self.shared_timed] = .{ .width = @intCast(rows), .ms = ms };
            self.shared_timed += 1;
        }
    }
}

pub fn now() f64 {
    if (comptime !@import("builtin").os.tag.isDarwin()) return 0;
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) * 1e-6;
}

pub fn snapBytes(ptr: *anyopaque, at: u32) u64 {
    const self = cast(ptr);
    return snapshot.bytesFor(at, self.model.weight_plan.n_visits, self.model.slidingRing()) + if (self.drafter) |d| d.snapBytes(at) else 0;
}

pub fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
    const self = cast(ptr);
    try self.drain();
    const stream: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
    const cache = try self.cacheOf(stream);
    try self.flushCommit(cache);
    if (cache.len != at or cache.pending != null) return error.SnapshotOutOfStep;
    const snap = try self.gpa.create(SavedSnap);
    errdefer self.gpa.destroy(snap);
    snap.* = .{ .target = try snapshot.save(self.model.device, self.model.queue, cache) };
    errdefer snap.target.deinit();
    if (self.drafter) |d| {
        snap.dspark = try d.saveSnap(stream, at, cache.tap.buf, cache.tap.start, cache.tap.rows);
    }
    if (self.follow) |f| {
        snap.target.setResident(f);
        if (snap.dspark) |*ds| ds.setResident(f);
    }
    return snap;
}

pub fn snapRestore(_: *anyopaque, _: ?*anyopaque, _: *anyopaque) anyerror!void {
    return error.BackendRestores;
}

pub fn snapDrop(ptr: *anyopaque, saved: *anyopaque) void {
    const snap: *SavedSnap = @ptrCast(@alignCast(saved));
    if (snap.dspark) |*ds| ds.free();
    snap.target.deinit();
    cast(ptr).gpa.destroy(snap);
}

fn gib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 30);
}

pub fn minMaskWords(vocab_len: usize) usize {
    return (vocab_len + 31) / 32;
}

pub fn maskStride(masks_len: usize, rows: usize, unpadded_vocab: usize) !usize {
    if (masks_len == 0) return 0;
    if (rows == 0 or masks_len % rows != 0) return error.InvalidInklingMask;
    const words = masks_len / rows;
    if (words < minMaskWords(unpadded_vocab)) return error.InvalidInklingMask;
    return words;
}

/// Whether a verify window's held/tokens shape is accepted (GPU-held drafts require DFlash2 and empty host tokens).
pub fn heldWindowValid(held: u32, tokens_len: usize, has_df2: bool) bool {
    return held == 0 or (tokens_len == 0 and has_df2);
}

pub fn planVerifyBatch(slots: []const SlotReq) BatchPlan {
    var any_logits = false;
    var any_argmax = false;
    for (slots) |s| {
        const can_argmax = Metal.sampled(s.sampling) == null and !s.has_masks;
        if (can_argmax) any_argmax = true;
        if (!can_argmax or s.has_logprobs) any_logits = true;
    }
    const mode: fwd.LogitMode = if (!any_logits)
        .argmax
    else if (any_argmax)
        .both
    else
        .logits;
    return .{ .mode = mode, .write_logits = any_logits };
}

pub fn greedyArgmax(l: []const f32) u32 {
    std.debug.assert(l.len > 0);
    var best: usize = 0;
    for (l[1..], 1..) |w, id| if (w > l[best]) {
        best = id;
    };
    return @intCast(best);
}

pub fn firstLogprobRow(l: []const f32, first_token: ?u32, count: u8) lanes.LogprobRow {
    return logprobRow(l, first_token orelse greedyArgmax(l), count);
}

pub fn logprobRow(l: []const f32, pick: u32, count: u8) lanes.LogprobRow {
    const top = lanes.logprob.max_top;
    var most: f64 = -std.math.inf(f64);
    for (l) |w| most = @max(most, w);
    var sum: f64 = 0;
    for (l) |w| sum += @exp(@as(f64, w) - most);
    const lse: f32 = @floatCast(most + @log(sum));
    var r: lanes.LogprobRow = .{ .token = pick, .logprob = l[pick] - lse, .count = 0 };
    var filled: usize = 0;
    for (l, 0..) |w, id| {
        if (filled == top and w <= r.logprobs[top - 1] + lse) continue;
        var at = @min(filled, top - 1);
        while (at > 0 and w > r.logprobs[at - 1] + lse) : (at -= 1) {
            r.ids[at] = r.ids[at - 1];
            r.logprobs[at] = r.logprobs[at - 1];
        }
        r.ids[at] = @intCast(id);
        r.logprobs[at] = w - lse;
        filled = @min(filled + 1, top);
    }
    r.count = @min(count, top);
    return r;
}

test "firstLogprobRow uses stored first token or falls back to greedy argmax" {
    const logits = [_]f32{ 0, -1, -2, -3 };
    const sampled = firstLogprobRow(&logits, 3, 0);
    try std.testing.expectEqual(@as(u32, 3), sampled.token);
    const fallback = firstLogprobRow(&logits, null, 2);
    try std.testing.expectEqual(@as(u32, 0), fallback.token);
    try std.testing.expectEqual(@as(u8, 2), fallback.count);
    const lse = @log(@as(f64, 1) + @exp(-@as(f64, 1)) + @exp(-@as(f64, 2)) + @exp(-@as(f64, 3)));
    try std.testing.expectApproxEqAbs(@as(f32, -3) - @as(f32, @floatCast(lse)), sampled.logprob, 1e-6);
}

test "heldWindowValid accepts GPU-held DFlash2 windows and rejects mixed or drafterless held windows" {
    try std.testing.expect(heldWindowValid(0, 0, false));
    try std.testing.expect(heldWindowValid(0, 3, false));
    try std.testing.expect(heldWindowValid(7, 0, true));
    try std.testing.expect(!heldWindowValid(7, 0, false));
    try std.testing.expect(!heldWindowValid(3, 1, true));
}
