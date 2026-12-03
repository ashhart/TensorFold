//! Prefill, stepped prefill, cancellation, and cache admission for Dory Metal backend.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const st = @import("metal_state.zig");
const dc = @import("metal_dflash2_config.zig");
const fwd = @import("metal_run.zig");
const parent = @import("metal_backend.zig");

const Metal = parent.Metal;
const Fill = parent.Fill;
const SavedSnap = parent.SavedSnap;
const be = lanes.backend;

const PrefillFlight = struct {
    cb: mtl.CommandBuffer,
    rows: usize,
};

fn waitPrefillSlot(self: *Metal, slot: *?PrefillFlight, cache: *st.Cache, stream: ?*lanes.Stream) !void {
    const fl = slot.* orelse return;
    slot.* = null;
    defer fl.cb.release();
    fl.cb.wait();
    if (fl.cb.failure()) |msg| {
        std.log.err("dory prefill failed: {s}", .{msg});
        return error.GpuFailed;
    }
    cache.len += fl.rows;
    if (stream) |sm| lanes.prefill_widths.completed(self.gpa, sm, fl.rows);
}

pub fn feed(self: *Metal, cache: *st.Cache, ids: []const u32, stream: ?*lanes.Stream) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var rname_buf: [32]u8 = undefined;
    self.model.queue.roundBegin(std.fmt.bufPrint(&rname_buf, "dory_pf_{d}_{d}", .{ cache.len, ids.len }) catch "dory_pf");
    defer self.model.queue.roundEnd();
    const max_chunk: usize = self.model.prompt_rows;
    const keep_tail = dc.global_window + dc.max_block;
    const has_marks = if (stream) |sm| sm.reuse.marks.len > 0 else false;

    if (ids.len <= max_chunk and !has_marks) {
        if (stream) |sm| if (sm.isCancelled()) return error.Cancelled;
        const s = if (ids.len > self.model.batch_rows or (ids.len > st.window_rows and self.prompt != null))
            try self.ensurePrompt()
        else
            &self.scratch;
        const need_taps = s.taps != null;
        @memcpy(s.ids.slice(u32, ids.len), ids);
        const p0 = cache.len;
        const cb = self.model.queue.commandBuffer();
        try fwd.encode(cb, self.model, s, &.{.{ .cache = cache, .p0 = p0, .rows = ids.len }}, .{
            .head0 = ids.len - 1,
            .heads = 1,
            .logits_dst = fwd.b(cache.logits),
            .taps_dst = if (need_taps) fwd.b(s.taps.?) else null,
            .sync_r1_out = self.options.r1_cascade,
        });
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("dory prefill failed: {s}", .{msg});
            return error.GpuFailed;
        }
        cache.len += ids.len;
        if (need_taps) {
            const tb = s.taps.?;
            cache.tap = .{ .buf = tb, .off = 0, .start = p0, .rows = ids.len };
            if (self.sink) |sink| if (stream) |sm| {
                const width = self.tapBytes();
                try sink.take(sink.ptr, sm, .{
                    .buffer = @intFromPtr(tb.id),
                    .offset = 0,
                    .rows = @intCast(ids.len),
                    .row_bytes = @intCast(width),
                    .space = .device,
                    .dtype = .bf16,
                }, p0);
            };
        }
        if (stream) |sm| lanes.prefill_widths.completed(self.gpa, sm, ids.len);
        return;
    }

    // 2-banked async multi-chunk prefill CB chaining: overlaps CPU encode of chunk k+1 with GPU execution of chunk k.
    var in_flight: [2]?PrefillFlight = .{ null, null };
    var bank: usize = 0;
    var p_cursor: usize = cache.len;
    errdefer {
        for (&in_flight) |*slot| {
            if (slot.*) |fl| {
                fl.cb.wait();
                fl.cb.release();
                slot.* = null;
            }
        }
    }

    var at: usize = 0;
    const full_len: usize = cache.len + ids.len;
    while (at < ids.len) {
        if (stream) |sm| if (sm.isCancelled()) return error.Cancelled;
        try waitPrefillSlot(self, &in_flight[bank], cache, stream);
        const p0 = p_cursor;
        var chunk_len = @min(ids.len - at, max_chunk);
        if (stream) |sm| {
            for (sm.reuse.marks) |mk| {
                if (mk > p0 and mk < p0 + chunk_len) chunk_len = mk - p0;
            }
        }
        const end = at + chunk_len;
        const p_end = p0 + chunk_len;
        const chunk = ids[at..end];
        const s = if (chunk.len > st.window_rows) try self.ensurePrompt() else &self.scratch;
        const want_logits = end == ids.len;
        const at_mark = if (stream) |sm| std.mem.indexOfScalar(u32, sm.reuse.marks, @intCast(p_end)) != null else false;
        var near_mark = false;
        if (stream) |sm| {
            for (sm.reuse.marks) |mk| {
                if (mk >= p_end and p_end > mk -| keep_tail) {
                    near_mark = true;
                    break;
                }
            }
        }
        const need_taps = s.taps != null and (self.sink != null or want_logits) and (p_end > full_len -| keep_tail or near_mark);
        const bank_off = bank * s.rows;
        @memcpy(s.ids.slice(u32, 2 * s.rows)[bank_off .. bank_off + chunk.len], chunk);
        p_cursor = p_end;
        const cb = self.model.queue.commandBuffer();
        _ = cb.retain();
        errdefer cb.release();
        try fwd.encode(cb, self.model, s, &.{.{ .cache = cache, .p0 = p0, .rows = chunk.len }}, .{
            .head0 = if (want_logits) chunk.len - 1 else 0,
            .heads = if (want_logits) 1 else 0,
            .ids = fwd.bo(s.ids, bank_off * 4),
            .logits_dst = if (want_logits) fwd.b(cache.logits) else null,
            .taps_dst = if (need_taps) fwd.b(s.taps.?) else null,
            .sync_r1_out = self.options.r1_cascade,
        });
        cb.commit();
        in_flight[bank] = .{ .cb = cb, .rows = chunk.len };
        if (need_taps or at_mark) {
            try waitPrefillSlot(self, &in_flight[1 - bank], cache, stream);
            try waitPrefillSlot(self, &in_flight[bank], cache, stream);
            if (need_taps) {
                const tb = s.taps.?;
                cache.tap = .{ .buf = tb, .off = 0, .start = p0, .rows = chunk.len };
                if (self.sink) |sink| if (stream) |sm| {
                    const width = self.tapBytes();
                    try sink.take(sink.ptr, sm, .{
                        .buffer = @intFromPtr(tb.id),
                        .offset = 0,
                        .rows = @intCast(chunk.len),
                        .row_bytes = @intCast(width),
                        .space = .device,
                        .dtype = .bf16,
                    }, p0);
                };
            }
            if (at_mark) {
                if (stream) |sm| if (sm.reuse.hook) |hk| hk.at(hk.ptr, sm, @intCast(p_end));
            }
        }
        bank ^= 1;
        at = end;
    }
    try waitPrefillSlot(self, &in_flight[bank], cache, stream);
    try waitPrefillSlot(self, &in_flight[1 - bank], cache, stream);
}

pub fn openCache(self: *Metal, stream: *lanes.Stream) !*st.Cache {
    const ids = stream.prompt();
    if (ids.len == 0 or ids.len + stream.max_new > self.options.capacity or self.caches.contains(stream))
        return error.InvalidDoryPrompt;
    if (stream.images.len > 0) return error.DoryHasNoImageTower;
    const cap = ids.len + stream.max_new + st.window_rows;
    const need = st.cacheBytesWithR1(self.model.config, self.model.sched, cap, self.model.sliding_ring, self.options.r1_cascade);
    if (self.held_bytes + need > self.options.budget) return error.DoryCachesFull;
    if (self.room) |r| r.fit(r.ctx, self.options.budget -| (self.held_bytes + need), stream.reuse.saved, ids);

    const cache = try self.gpa.create(st.Cache);
    errdefer self.gpa.destroy(cache);
    cache.* = try st.Cache.initWithR1(self.model.device, self.model.config, self.model.sched, cap, self.model.sliding_ring, self.options.r1_cascade);
    errdefer cache.deinit();
    cache.setResident(self.follow);
    try self.caches.put(self.gpa, stream, cache);
    errdefer _ = self.caches.remove(stream);
    self.held_bytes += need;
    errdefer self.held_bytes -= need;
    stream.cached = 0;
    if (stream.reuse.saved) |saved| {
        const sn: *const SavedSnap = @ptrCast(@alignCast(saved));
        if (sn.target.at > 0 and sn.target.at < ids.len) {
            if (self.restoreSnap(cache, stream, sn)) {
                stream.cached = sn.target.at;
            } else |_| {
                cache.len = 0;
                cache.r1_out_synced = 0;
                cache.r1_len = 0;
                if (self.drafter_snap) |ds| ds.reset(ds.ctx, stream);
                stream.reuse_failed = true;
            }
        } else stream.reuse_failed = true;
    }
    stream.fill_at.store(@intCast(cache.len), .monotonic);
    return cache;
}

pub fn opening(self: *Metal, stream: *lanes.Stream) !*Fill {
    const cache = try openCache(self, stream);
    errdefer drop(self, stream);
    try self.fills.put(self.gpa, stream, .{ .at = cache.len });
    return self.fills.getPtr(stream).?;
}

pub fn closing(self: *Metal, stream: *lanes.Stream) void {
    _ = self.fills.remove(stream);
}

pub fn drop(self: *Metal, stream: *lanes.Stream) void {
    closing(self, stream);
    if (self.drafter_snap) |ds| ds.release_preopened(ds.ctx, stream);
    if (self.caches.fetchRemove(stream)) |entry| {
        self.held_bytes -|= st.cacheBytesWithR1(self.model.config, self.model.sched, entry.value.capacity, self.model.sliding_ring, self.options.r1_cascade);
        entry.value.deinit();
        self.gpa.destroy(entry.value);
    }
}

pub fn prefillFn(ptr: *anyopaque, stream: *lanes.Stream) !void {
    const self = Metal.cast(ptr);
    try self.drain();
    const cache = try openCache(self, stream);
    errdefer drop(self, stream);
    try feed(self, cache, stream.prompt()[cache.len..], stream);
    stream.fill_at.store(@intCast(cache.len), .monotonic);
}

/// Non-blocking single-chunk prefill step so active 2DSD-DFlash decode streams interleave without HOL blocking.
pub fn prefillStepFn(ptr: *anyopaque, stream: *lanes.Stream, max_rows: u32) !bool {
    const self = Metal.cast(ptr);
    try self.drain();
    if (stream.isCancelled()) {
        if (self.fills.get(stream)) |f| stream.keepInterruptedPrefill(@intCast(f.at));
        closing(self, stream);
        return error.Cancelled;
    }
    const f = self.fills.getPtr(stream) orelse try opening(self, stream);
    errdefer drop(self, stream);
    const cache = try self.cacheOf(stream);
    const ids = stream.prompt();
    const max_chunk: usize = self.model.prompt_rows;
    const cap_rows: usize = if (max_rows > 0) @min(max_chunk, @as(usize, max_rows)) else max_chunk;
    var end: usize = @min(ids.len, f.at + cap_rows);
    for (stream.chunks) |boundary| if (boundary > f.at) {
        end = @min(end, boundary);
        break;
    };
    for (stream.reuse.marks) |mk| if (mk > f.at and mk < end) {
        end = mk;
    };
    const chunk = ids[f.at..end];
    const done = end == ids.len;
    const at_mark = std.mem.indexOfScalar(u32, stream.reuse.marks, @intCast(end)) != null;
    const s = if (chunk.len > self.model.batch_rows or (chunk.len > st.window_rows and self.prompt != null))
        try self.ensurePrompt()
    else
        &self.scratch;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    @memcpy(s.ids.slice(u32, chunk.len), chunk);
    const p0 = cache.len;
    const cb = self.model.queue.commandBuffer();
    try fwd.encode(cb, self.model, s, &.{.{ .cache = cache, .p0 = p0, .rows = chunk.len }}, .{
        .head0 = if (done) chunk.len - 1 else 0,
        .heads = if (done) 1 else 0,
        .logits_dst = if (done) fwd.b(cache.logits) else null,
        .taps_dst = if (s.taps) |tb| fwd.b(tb) else null,
        .sync_r1_out = self.options.r1_cascade,
    });
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("dory prefill step failed: {s}", .{msg});
        return error.GpuFailed;
    }
    cache.len += chunk.len;
    if (s.taps) |tb| {
        cache.tap = .{ .buf = tb, .off = 0, .start = p0, .rows = chunk.len };
        const feat: be.Features = .{
            .buffer = @intFromPtr(tb.id),
            .offset = 0,
            .rows = @intCast(chunk.len),
            .row_bytes = @intCast(self.tapBytes()),
            .space = .device,
            .dtype = .bf16,
        };
        if (self.sink) |sink| {
            try sink.take(sink.ptr, stream, feat, p0);
        } else if (at_mark) {
            if (self.drafter_snap) |ds| try ds.absorb_tap(ds.ctx, stream, feat, p0);
        }
    }
    if (at_mark) {
        if (stream.reuse.hook) |hk| hk.at(hk.ptr, stream, @intCast(end));
    }
    f.at = end;
    stream.fill_at.store(@intCast(end), .monotonic);
    lanes.prefill_widths.completed(self.gpa, stream, chunk.len);
    if (done) closing(self, stream);
    return done;
}

pub fn cancelPrefillFn(ptr: *anyopaque, stream: *lanes.Stream) !void {
    const self = Metal.cast(ptr);
    if (self.fills.get(stream)) |f| stream.keepInterruptedPrefill(@intCast(f.at));
}
