//! Qwen recurrence, windows and keyed draws behind the existing lane engine's backend interface.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const c = @import("config.zig");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const Model = @import("model.zig").Model;
const kvp = @import("../../core/metal_kv_pages.zig");
const explain = @import("explain.zig");
const kv = @import("../../core/kv_pool.zig");
const be = lanes.backend;

test "zero grant: an attached Qwen drafter resumes after a long shared skip" {
    var b: Metal = undefined;
    b.width = 16;
    b.options = .{ .capacity = 512, .streams = 16 };
    try lanes.shared_draft_check.check(b.facts(), true);
}
const snapshot = @import("snapshot.zig");
const prefill = @import("prefill.zig");

fn fastPath() !bool {
    const settings = @import("sys").environment;
    comptime settings.registered("TF_QWEN35_METAL_SERIAL");
    return !(try settings.read(bool, "TF_QWEN35_METAL_SERIAL", false));
}

fn gpuGreedy(stream: *const lanes.Stream, fast: bool, masked: bool) bool {
    return fwd.gpuPick(fast, stream.sampling != null, stream.logprobs != null, masked);
}

pub const Options = struct { capacity: usize, chunk: usize = 128, streams: u32 = 8 };

pub const Metal = struct {
    residency: ?mtl.ResidencySet.Follow = null,
    gpa: std.mem.Allocator,
    model: *Model,
    options: Options,
    fast: bool,
    scratch: st.Scratch,
    width: u32 = 1,
    caches: std.AutoHashMapUnmanaged(*lanes.Stream, *st.Cache) = .empty,
    pages: ?*kvp.Pages = null, // TF_QWEN35_METAL_KV_PAGES=1: the streams' keys and values in the core pool's pages
    taken: []bool = &.{}, // a lane a paged stream holds
    fills: std.AutoHashMapUnmanaged(*lanes.Stream, usize) = .empty, // each stepped prompt pass's next row (#3021)
    snap_pool: mtl.kv_copy.BufferPool = .{},
    snap_room: ?struct { ctx: *anyopaque, read: *const fn (*anyopaque) u64 } = null,

    pub fn init(gpa: std.mem.Allocator, model: *Model, options: Options) !*Metal {
        const out = try gpa.create(Metal);
        errdefer gpa.destroy(out);
        out.* = .{ .gpa = gpa, .model = model, .options = options, .fast = try fastPath(), .scratch = try st.Scratch.init(gpa, model.device, @max(options.chunk, st.batch_rows), options.capacity) };
        errdefer out.scratch.deinit();
        // The share's fp16 columns change logit bits; the lane check runs the GPU pipeline, then the share reattaches.
        const share = model.ane;
        model.ane = null;
        defer model.ane = share;
        @import("qualify.zig").check(model, &out.scratch) catch |err| switch (err) {
            error.QwenCacheLengthMismatch, error.QwenRecurrenceMismatch, error.QwenAttentionCacheMismatch, error.QwenWindowLogitsMismatch, error.QwenCommittedLogitsMismatch => {
                std.log.warn("Qwen wider lanes failed the local exactness check ({s}); keeping one-row lane rounds", .{@errorName(err)});
                explain.reportWidth(out.width);
                return out;
            },
            else => return err,
        };
        out.width = st.window_rows;
        explain.reportWidth(out.width);
        return out;
    }

    pub fn deinit(self: *Metal) void {
        mtl.resident.streams.set(self, null);
        var it = self.caches.valueIterator();
        while (it.next()) |cache| {
            cache.*.deinit();
            self.gpa.destroy(cache.*);
        }
        self.caches.deinit(self.gpa);
        self.fills.deinit(self.gpa);
        self.snap_pool.deinit(self.gpa);
        if (self.pages) |p| p.deinit();
        self.gpa.free(self.taken);
        self.scratch.deinit();
        self.gpa.destroy(self);
    }

    pub fn facts(self: *const Metal) lanes.Model {
        return .{ .exact_width = self.width, .hidden_rows = self.width > 1, .batch_rows = st.batch_rows, .max_streams = self.options.streams, .streams_exact = true };
    }

    pub fn backend(self: *Metal) be.Backend {
        return .{ .ptr = self, .vtable = &.{ .prefill = prefillFn, .prefill_step = prefillStepFn, .cancel_prefill = cancelPrefillFn, .first = firstFn, .first_masked = firstMaskedFn, .queue = queueFn, .read = readFn, .verify = verifyFn, .keep = keepFn, .draft = draftFn, .release = releaseFn, .reports_fill = true } };
    }

    fn cast(ptr: *anyopaque) *Metal {
        return @ptrCast(@alignCast(ptr));
    }

    fn cacheOf(self: *Metal, stream: *lanes.Stream) !*st.Cache {
        return self.caches.get(stream) orelse error.UnknownQwenStream;
    }

    /// `lanes_n` streams over `pages` pages of the planned layout, the arena and tables in the residency set.
    pub fn attachPages(self: *Metal, l: kv.Layout, lanes_n: u32, pages: usize, most_tokens: u64) !void {
        const sized = kvp.Pages.bytes(l, lanes_n, pages, most_tokens);
        if (sized.arena > self.model.device.maxBufferLength()) return error.ArenaTooLarge;
        const arena = try self.scratch.memory.alloc(@intCast(sized.arena));
        const tables = try self.scratch.memory.alloc(@intCast(sized.tables));
        self.taken = try self.gpa.alloc(bool, lanes_n);
        @memset(self.taken, false);
        self.pages = try kvp.Pages.initIn(self.gpa, l, lanes_n, pages, most_tokens, arena, tables);
        self.options.streams = lanes_n;
    }

    pub fn newCache(self: *Metal, capacity: usize) !*st.Cache {
        return self.newPagedCache(capacity, null);
    }

    fn newPagedCache(self: *Metal, capacity: usize, paged: ?st.Paged) !*st.Cache {
        const cache = try self.gpa.create(st.Cache);
        errdefer self.gpa.destroy(cache);
        cache.* = try st.Cache.initPaged(self.gpa, self.model.device, capacity, paged);
        cache.memory.setResident(self.residency);
        return cache;
    }

    fn prefillFn(ptr: *anyopaque, stream: *lanes.Stream) !void {
        const self = cast(ptr);
        const cache = try self.opening(stream);
        errdefer self.drop(stream);
        try prefill.run(cache, stream, self.options.chunk, self, promptChunk, snapshot);
    }

    /// The prompt checked, a lane admitted (paged) and the stream's cache made: what a pass runs on.
    fn opening(self: *Metal, stream: *lanes.Stream) !*st.Cache {
        const ids = stream.prompt();
        if (ids.len == 0 or ids.len + stream.max_new > self.options.capacity or self.caches.contains(stream)) return error.InvalidQwenPrompt;
        const capacity = @min(self.options.capacity, ids.len + stream.max_new + st.window_rows);
        const paged = try admitLane(self, capacity);
        errdefer if (paged) |p| leaveLane(self, p.lane);
        const cache = try self.newPagedCache(capacity, paged);
        errdefer self.gpa.destroy(cache);
        errdefer cache.deinit();
        try self.caches.put(self.gpa, stream, cache);
        return cache;
    }

    /// One chunk a call at the whole pass's cuts, each through promptChunk (no chunk_invariant: `max_rows` unused).
    fn prefillStepFn(ptr: *anyopaque, stream: *lanes.Stream, _: u32) !bool {
        const self = cast(ptr);
        if (!self.fills.contains(stream)) {
            const cache = try self.opening(stream);
            errdefer self.drop(stream);
            const at = prefill.open(cache, stream, snapshot);
            if (stream.reuse_failed) try lanes.memory_restore.refuseFallback(stream); // never a placeholder row as text
            try self.fills.put(self.gpa, stream, at);
        }
        errdefer self.drop(stream);
        const done = try prefill.step(try self.cacheOf(stream), stream, self.fills.getPtr(stream).?, self.options.chunk, self, promptChunk);
        if (done) _ = self.fills.remove(stream);
        return done;
    }

    /// The host cancels between chunks: the state at the last chunk's end is kept (no prompt work runs).
    fn cancelPrefillFn(ptr: *anyopaque, stream: *lanes.Stream) !void {
        const self = cast(ptr);
        if (self.fills.get(stream)) |at| stream.keepInterruptedPrefill(@intCast(at));
    }

    /// A pass that failed, or a stream that leaves (mid-pass too): its row, lane and cache go.
    fn drop(self: *Metal, stream: *lanes.Stream) void {
        _ = self.fills.remove(stream);
        if (self.caches.fetchRemove(stream)) |entry| {
            if (entry.value.paged) |p| leaveLane(self, p.lane);
            entry.value.deinit();
            self.gpa.destroy(entry.value);
        }
    }

    fn promptChunk(self: *Metal, cache: *st.Cache, ids: []const u32) !void {
        try coverRows(cache, cache.len + ids.len);
        try fwd.run(self.model, &self.scratch, &.{.{ .cache = cache, .rows = ids.len }}, ids, false, .last, self.fast, &.{});
    }

    fn firstFn(ptr: *anyopaque, stream: *lanes.Stream, position: u64) !u64 {
        const self = cast(ptr);
        const cache = try self.cacheOf(stream);
        if (position != cache.len) return error.InvalidQwenPosition;
        if (gpuGreedy(stream, self.fast, false)) {
            try fwd.greedyOne(self.model, cache.logits, 0, self.scratch.picks, 0);
            const token = self.scratch.picks.slice(u32, 1)[0];
            if (token != fwd.no_pick) return token;
        }
        return try draw(self.gpa, cache.logits.slice(u16, c.vocab), stream.sampling, position, &.{});
    }

    fn firstMaskedFn(ptr: *anyopaque, stream: *lanes.Stream, position: u64, mask: []const u32) !u64 {
        const self = cast(ptr);
        const cache = try self.cacheOf(stream);
        if (position != cache.len) return error.InvalidQwenPosition;
        return try draw(self.gpa, cache.logits.slice(u16, c.vocab), stream.sampling, position, mask);
    }

    fn queueFn(ptr: *anyopaque, stream: *lanes.Stream, feed: be.Feed, position: u64) !u64 {
        const self = cast(ptr);
        const cache = try self.cacheOf(stream);
        if (position != cache.len + 1) return error.InvalidQwenPosition;
        const token: u32 = switch (feed) {
            .value => |v| v,
            .handle => |h| @intCast(h),
        };
        try coverRows(cache, cache.len + 1);
        const gpu = gpuGreedy(stream, self.fast, false);
        try fwd.run(self.model, &self.scratch, &.{.{ .cache = cache, .rows = 1 }}, &.{token}, false, .all, self.fast, &.{gpu});
        if (gpu) {
            const pick = self.scratch.picks.slice(u32, 1)[0];
            if (pick != fwd.no_pick) return pick;
            return try draw(self.gpa, self.scratch.logits.slice(u16, c.vocab), stream.sampling, position, &.{});
        }
        return try draw(self.gpa, cache.logits.slice(u16, c.vocab), stream.sampling, position, &.{});
    }

    fn readFn(_: *anyopaque, handle: u64) !u32 {
        if (handle >= c.vocab) return error.InvalidQwenToken;
        return @intCast(handle);
    }

    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
        const self = cast(ptr);
        var gpu: [st.batch_rows]bool = @splat(false);
        var segments: [st.batch_rows]fwd.Segment = undefined;
        var ids: [st.batch_rows]u32 = undefined;
        var total: usize = 0;
        if (windows.len > segments.len or windows.len != out.len) return error.InvalidQwenWindows;
        for (windows, 0..) |w, i| {
            const rows = w.rows();
            if (w.parents != null or w.held != 0 or rows > st.window_rows or total + rows > st.batch_rows or w.positions.len != rows) return error.UnsupportedQwenWindow;
            if (w.masks.len != 0 and w.masks.len != rows * mask_words) return error.InvalidQwenMasks;
            const cache = try self.cacheOf(w.stream);
            for (w.positions, 0..) |p, r| if (p != cache.len + r + 1) return error.InvalidQwenPosition;
            try coverRows(cache, cache.len + rows);
            segments[i] = .{ .cache = cache, .rows = rows };
            gpu[i] = gpuGreedy(w.stream, self.fast, w.masks.len != 0);
            ids[total] = w.pending;
            @memcpy(ids[total + 1 ..][0..w.tokens.len], w.tokens);
            total += rows;
        }
        try fwd.run(self.model, &self.scratch, segments[0..windows.len], ids[0..total], true, .all, self.fast, gpu[0..windows.len]);
        const logits = self.scratch.logits.slice(u16, total * c.vocab);
        var base: usize = 0;
        for (windows, out, 0..) |w, o, i| {
            if (o.sampled.len != w.rows() or o.drafts.len != w.tokens.len) return error.InvalidQwenOutputs;
            for (o.sampled, w.positions, 0..) |*t, p, r| {
                const mask = if (w.masks.len > 0) w.masks[r * mask_words ..][0..mask_words] else &.{};
                if (gpu[i]) {
                    const pick = self.scratch.picks.slice(u32, total)[base + r];
                    if (pick != fwd.no_pick) {
                        t.* = pick;
                        continue;
                    }
                }
                t.* = try draw(self.gpa, logits[(base + r) * c.vocab ..][0..c.vocab], w.stream.sampling, p, mask);
            }
            @memcpy(o.drafts, w.tokens);
            base += w.rows();
        }
    }

    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
        const self = cast(ptr);
        for (windows, paths) |w, path| try (try self.cacheOf(w.stream)).keep(&self.scratch, path);
    }

    fn draftFn(_: *anyopaque, requests: []const be.DraftRequest) !void {
        for (requests) |r| if (r.depth != 0) return error.QwenCheckpointHasNoDraftHead;
    }

    fn releaseFn(ptr: *anyopaque, stream: *lanes.Stream) void {
        cast(ptr).drop(stream);
    }
};

pub const Snaps = struct {
    fn metal(ptr: *anyopaque) *Metal {
        return @ptrCast(@alignCast(ptr));
    }
    pub fn bytes(_: *anyopaque, at: u32) u64 {
        return snapshot.bytes(at);
    }
    pub fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
        const self = metal(ptr);
        const cache = try self.cacheOf(@ptrCast(@alignCast(owner orelse return error.NoStream)));
        return @ptrCast(try snapshot.savePooled(self.gpa, &self.snap_pool, cache, at));
    }
    pub fn restore(_: *anyopaque, _: ?*anyopaque, _: *anyopaque) anyerror!void {
        return error.RestoredInPrefill;
    }
    pub fn drop(ptr: *anyopaque, saved: *anyopaque) void {
        const self = metal(ptr);
        snapshot.dropPooled(self.gpa, &self.snap_pool, @ptrCast(@alignCast(saved)));
    }
    pub fn charged(_: *anyopaque, saved: *anyopaque) u64 {
        const snap: *const snapshot.Snap = @ptrCast(@alignCast(saved));
        return snap.charge();
    }
    pub fn spare(ptr: *anyopaque) u64 {
        return metal(ptr).snap_pool.spare();
    }
    pub fn trim(ptr: *anyopaque, room: u64) void {
        const self = metal(ptr);
        self.snap_pool.trim(self.gpa, @intCast(@min(room, std.math.maxInt(usize))));
    }
    pub fn reuses(ptr: *anyopaque, at: u32) bool {
        const self = metal(ptr);
        const room = self.snap_room orelse return false;
        const want: usize = @intCast(snapshot.bytes(at));
        return self.snap_pool.fitsSave(want, want, 0, room.read(room.ctx));
    }
};

/// A free lane with `capacity` rows' pages promised, or null unpaged; LaneMemory: none free or the pool is full now.
fn admitLane(self: *Metal, capacity: usize) !?st.Paged {
    const p = self.pages orelse return null;
    const lane = for (self.taken, 0..) |t, i| {
        if (!t) break i;
    } else return error.LaneMemory;
    try p.admit(lane, p.layout.pages(capacity));
    self.taken[lane] = true;
    return .{ .pages = p, .lane = lane };
}

/// A paged stream holds the pages of its first `rows` rows before a pass writes them.
fn coverRows(cache: *st.Cache, rows: usize) !void {
    if (cache.paged) |p| try p.pages.cover(p.lane, rows);
}

/// The lane's stream ended: its pages and promise go back, the lane is free.
fn leaveLane(self: *Metal, lane: usize) void {
    self.pages.?.finish(lane);
    self.taken[lane] = false;
}

const draws = @import("draw.zig");
const mask_words = draws.mask_words;
pub const value = draws.value;
pub const draw = draws.draw;

test {
    _ = draws;
    _ = @import("model.zig");
}
