//! Inkling 2 Mini behind the lane engine: independent visit state and exact copy-window rollback.
const builtin = @import("builtin");
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const fwd_ops = @import("forward_ops.zig");
const Model = @import("model.zig").Model;
const snapshot = @import("snapshot.zig");
const img = @import("images.zig");
const drafter_snap = @import("drafter_snap.zig");
const policy = @import("gpu_tokens_policy.zig");
const draws = @import("draw.zig");
const flight = @import("flight.zig");
const sample = @import("sample.zig");
const warm_ops = @import("backend_warm.zig");
const be = lanes.backend;
const decode_steps = @import("backend_decode.zig");
const prof = @import("profile.zig");

pub const DrafterHandle = drafter_snap.Drafter;
pub const SavedSnap = drafter_snap.Saved;

pub const Options = policy.Options;
pub const validateTaps = policy.validateTaps;
const shared_widths = [_]usize{ 24, 32, 48, 64 };

/// The prompt cache gets the bytes left by live streams and never evicts the state being restored.
pub const Room = struct { ctx: *anyopaque, fit: *const fn (ctx: *anyopaque, bytes: u64, restoring: ?*anyopaque, prompt: []const u32) void };

pub const Metal = struct {
    gpa: std.mem.Allocator,
    model: *Model,
    options: Options,
    scratch: st.Scratch,
    prompt: st.Scratch,
    caches: std.AutoHashMapUnmanaged(*lanes.Stream, *st.Cache) = .empty,
    held: u64 = 0,
    room: ?Room = null,
    ring: flight.Ring,
    values: []f32,
    prepared: bool = false,
    prefill_chunks: bool = false,
    sink: ?be.FeatureSink = null,
    /// A forward's ms by window width, timed by `warm` / `measure`: the depth rule prices rounds with them.
    costs: [st.window_rows]lanes.config.Cost = undefined,
    timed: usize = 0,
    shared: [warm_ops.shared_widths.len]lanes.config.Cost = undefined,
    shared_timed: usize = 0,
    tap_gen: u64 = 0,
    drafter: ?DrafterHandle = null,
    verify_gen: u64 = 0,
    profile: ?prof.Profiler = null,
    commit_cb: ?mtl.CommandBuffer = null,
    commit_seq: u64 = 0,
    commit_active_seq: u64 = 0,
    test_fail_commit: if (builtin.is_test) bool else void = if (builtin.is_test) false else {},
    pub var fail_first_draw_for_test: if (builtin.is_test) bool else void = if (builtin.is_test) false else {};

    fn profilingEnabled() !bool {
        return @import("sys").environment.read(bool, "TF_INK2_PROF", false);
    }

    pub fn init(gpa: std.mem.Allocator, model: *Model, options: Options) !*Metal {
        const prefill_chunks = try @import("sys").environment.read(bool, "TF_INKLING2_PREFILL_CHUNKS", false);
        const profiling = try profilingEnabled();
        const out = try gpa.create(Metal);
        errdefer gpa.destroy(out);
        var scratch = try st.Scratch.init(model.device, st.batch_rows);
        errdefer scratch.deinit();
        var prompt = try st.Scratch.init(model.device, st.prompt_rows);
        errdefer prompt.deinit();
        var ring_state = try flight.Ring.init(gpa, model.device);
        errdefer ring_state.deinit();
        const values = try gpa.alloc(f32, model.config.text.unpadded_vocab);
        out.* = .{ .gpa = gpa, .model = model, .options = options, .scratch = scratch, .prompt = prompt, .ring = ring_state, .values = values, .profile = if (profiling) .{ .queue = model.queue } else null, .prefill_chunks = prefill_chunks };
        return out;
    }

    pub fn deinit(self: *Metal) void {
        self.settleCommit() catch {};
        if (self.profile) |*p| p.reportRest();
        self.ring.deinit();
        var it = self.caches.valueIterator();
        while (it.next()) |cache| {
            cache.*.deinit();
            self.gpa.destroy(cache.*);
        }
        self.caches.deinit(self.gpa);
        self.scratch.deinit();
        self.prompt.deinit();
        self.gpa.free(self.values);
        self.gpa.destroy(self);
    }

    pub fn createCache(self: *Metal, capacity: usize) !*st.Cache {
        const cache = try self.gpa.create(st.Cache);
        errdefer self.gpa.destroy(cache);
        cache.* = try st.Cache.init(self.model.device, capacity, &self.model.weight_plan);
        return cache;
    }

    pub fn facts(self: *const Metal) lanes.Model {
        return .{ .exact_width = st.window_rows, .gpu_tokens = policy.target(self.options.gpu_tokens, self.prepared, self.drafter != null), .hidden_rows = true, .batch_rows = st.batch_rows, .mtp = false, .speculate = false, .speculate_early = false, .drafts = 1, .max_streams = self.options.streams, .streams_exact = true, .window_costs = self.costs[0..self.timed], .shared_costs = self.shared[0..self.shared_timed] };
    }

    fn prepareFn(ptr: *anyopaque, taps: []const u32) !void {
        const self = cast(ptr);
        try self.ring.drain();
        try validateTaps(&self.model.config, taps);
        if (self.prepared) return;
        const device = self.model.device;
        const decode = self.scratch.taps orelse try device.buffer(st.captureBytes(st.batch_rows), mtl.ResourceOptions.shared);
        errdefer if (self.scratch.taps == null) decode.deinit();
        const prompt = self.prompt.taps orelse try device.buffer(st.captureBytes(st.prompt_rows), mtl.ResourceOptions.shared);
        errdefer if (self.prompt.taps == null) prompt.deinit();
        self.scratch.taps = decode;
        self.prompt.taps = prompt;
        self.prepared = true;
    }

    fn featuresFn(ptr: *anyopaque, stream: *lanes.Stream, taps: []const u32, start: u64, count: u32) !be.Features {
        const self = cast(ptr);
        try self.ring.drain();
        try validateTaps(&self.model.config, taps);
        if (!self.prepared) return error.UnpreparedInkling2Taps;
        if (self.commit_cb) |cb| if (cb.status() == .@"error") try self.settleCommit();
        const tp = (try self.cacheOf(stream)).tap;
        const buf = tp.buf orelse return error.Inkling2TapsNotHeld;
        const off = try st.featureOffset(tp, start, count, self.tap_gen);
        return .{ .buffer = @intFromPtr(buf.id), .offset = off, .rows = count, .row_bytes = @intCast(st.feature_row_bytes), .space = .device, .dtype = .bf16 };
    }

    fn prefillFeaturesFn(ptr: *anyopaque, stream: *lanes.Stream, taps: []const u32, sink: be.FeatureSink) !void {
        const self = cast(ptr);
        try validateTaps(&self.model.config, taps);
        if (!self.prepared) return error.UnpreparedInkling2Taps;
        self.sink = sink;
        defer self.sink = null;
        return prefillFn(ptr, stream);
    }

    pub fn nextTapGeneration(self: *Metal) u64 {
        self.tap_gen +%= 1;
        return self.tap_gen;
    }

    pub fn nextVerifyGeneration(self: *Metal) u64 {
        self.verify_gen +%= 1;
        return self.verify_gen;
    }

    pub fn backend(self: *Metal) be.Backend {
        return .{ .keep_full_lone = true, .ptr = self, .vtable = &.{ .prefill = prefillFn, .prepare_features = prepareFn, .features = featuresFn, .prefill_features = prefillFeaturesFn, .first = firstFn, .first_masked = firstMaskedFn, .queue = queueFn, .read = readFn, .verify = verifyFn, .keep = keepFn, .draft = draftFn, .release = releaseFn, .first_row = firstRowFn, .held = heldFn } };
    }

    fn cast(ptr: *anyopaque) *Metal {
        return @ptrCast(@alignCast(ptr));
    }

    pub fn cacheOf(self: *Metal, stream: *lanes.Stream) !*st.Cache {
        const cache = self.caches.get(stream) orelse return error.UnknownInklingStream;
        try cache.ensureUsable();
        return cache;
    }

    pub fn vocab(self: *const Metal) usize {
        return self.model.config.text.unpadded_vocab;
    }

    pub fn logits(self: *Metal, cache: *st.Cache) []const f32 {
        return cache.logits.slice(f32, self.vocab());
    }

    pub fn draw(self: *Metal, l: []const f32, sampling: ?lanes.Sampling, position: u64, mask: []const u32) !u32 {
        if (comptime @hasDecl(mtl, "recordHostDraw")) mtl.recordHostDraw(self.model.device);
        return draws.draw(self.gpa, l, self.values, sampling, position, mask);
    }

    pub const feed = @import("prefill_feed.zig").feed;

    fn nextCommitSeq(self: *Metal) u64 {
        self.commit_seq +%= 1;
        if (self.commit_seq == 0) self.commit_seq = 1;
        return self.commit_seq;
    }

    fn latchCommitFailure(self: *Metal, seq: u64) void {
        if (seq == 0) return;
        var it = self.caches.valueIterator();
        while (it.next()) |cache_ptr| {
            const cache = cache_ptr.*;
            if (cache.commit_seq == seq) cache.markCommitFailed();
        }
    }

    pub fn settleCommitWith(self: *Metal, cb: anytype) !void {
        const seq = self.commit_active_seq;
        self.commit_cb = null;
        self.commit_active_seq = 0;
        const cb_failed = if (cb) |buf| blk: {
            defer buf.release();
            buf.wait();
            const gpu_err = buf.failure();
            const status_err = buf.status() == .@"error";
            if (gpu_err) |msg| std.log.err("inkling2_loop keep commit: {s}", .{msg});
            if (gpu_err == null and status_err and !builtin.is_test) std.log.err("inkling2_loop keep commit: command buffer failed", .{});
            break :blk gpu_err != null or status_err;
        } else false;
        const injected = if (comptime builtin.is_test) blk: {
            if (seq == 0) break :blk false;
            const fail = self.test_fail_commit;
            self.test_fail_commit = false;
            break :blk fail;
        } else false;
        if (cb_failed or injected) {
            self.latchCommitFailure(seq);
            return error.GpuFailed;
        }
    }

    pub fn settleCommit(self: *Metal) !void {
        return self.settleCommitWith(self.commit_cb);
    }

    fn prefillFn(ptr: *anyopaque, stream: *lanes.Stream) !void {
        const self = cast(ptr);
        try self.settleCommit();
        try self.ring.drain();
        const ids = stream.prompt();
        if (self.caches.get(stream)) |existing| return if (existing.commit_failed) error.GpuFailed else error.InvalidInklingPrompt;
        if (ids.len == 0 or ids.len + stream.max_new > self.options.capacity) return error.InvalidInklingPrompt;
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
        var pictures = try img.Rows.init(self.gpa, self.options.images, stream, cache.len);
        defer pictures.deinit();
        try self.feed(cache, ids[cache.len..], stream, &pictures);
    }

    pub fn restoreSnap(self: *Metal, cache: *st.Cache, stream: *lanes.Stream, snap: *const SavedSnap) !void {
        if (self.drafter) |d| try d.restoreSnap(stream, if (snap.drafter) |*dr| dr else null, snap.target.at);
        try snapshot.restore(cache, self.model.queue, &snap.target);
    }

    pub fn warm(self: *Metal) !void {
        return warm_ops.warm(self);
    }

    /// Times 1..window_rows if not timed yet and 4-stream shared batches up to batch_rows.
    pub fn measure(self: *Metal) !void {
        return warm_ops.measure(self);
    }

    fn firstFn(ptr: *anyopaque, stream: *lanes.Stream, position: u64) !u64 {
        return cast(ptr).firstSlot(stream, position, &.{});
    }

    fn firstMaskedFn(ptr: *anyopaque, stream: *lanes.Stream, position: u64, mask: []const u32) !u64 {
        return cast(ptr).firstSlot(stream, position, mask);
    }

    fn drawFirstSlot(ctx: anytype, out: u64) !void {
        const self, const logits_buf, const how = ctx;
        if (comptime builtin.is_test) if (fail_first_draw_for_test) return error.GpuFailed;
        try sample.drawOne(self.model.queue, &self.model.sample, &self.model.glue, &self.scratch, .{ .buf = logits_buf }, .{ .how = how, .out = self.ring.slotOf(out) }, self.model.config.text.unpadded_vocab);
    }

    fn firstSlot(self: *Metal, stream: *lanes.Stream, position: u64, mask: []const u32) !u64 {
        const decode_start = if (self.profile != null) prof.now() else 0;
        try self.ring.drain();
        const cache = try self.cacheOf(stream);
        if (self.commit_active_seq != 0 and cache.commit_seq == self.commit_active_seq) try self.settleCommit();
        if (position != cache.len or cache.pending != null) return error.InvalidInklingPosition;
        if (!policy.request(self.options.gpu_tokens, self.prepared, self.drafter != null, stream) or mask.len > 0) {
            if (self.profile) |*p| p.noteRead();
            const draw_start = if (self.profile != null) prof.now() else 0;
            const handle = self.ring.put(try self.draw(self.logits(cache), stream.sampling, position, mask));
            if (self.profile) |*p| {
                const end = prof.now();
                p.host(.sampling, end - draw_start);
                _ = p.step(end - decode_start);
            }
            return handle;
        }
        return self.ring.drawSync(.{ self, cache.logits, sample.drawHow(stream.sampling, position) }, drawFirstSlot);
    }

    fn queueFn(ptr: *anyopaque, stream: *lanes.Stream, what: be.Feed, position: u64) !u64 {
        return decode_steps.queue(cast(ptr), stream, what, position);
    }
    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
        return decode_steps.verify(cast(ptr), windows, out);
    }

    fn readFn(ptr: *anyopaque, handle: u64) !u32 {
        const self = cast(ptr);
        return self.ring.read(handle, self.vocab());
    }

    fn firstRowFn(ptr: *anyopaque, stream: *lanes.Stream) !lanes.LogprobRow {
        const self = cast(ptr);
        try self.ring.drain();
        const cache = try self.cacheOf(stream);
        if (self.commit_active_seq != 0 and cache.commit_seq == self.commit_active_seq) try self.settleCommit();
        const l = self.logits(cache);
        return draws.firstLogprobRow(l, self.ring.slice(), self.ring.next, stream.logprobs orelse 0);
    }

    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
        const self = cast(ptr);
        try self.settleCommit();
        try self.ring.drain();
        if (windows.len != paths.len or windows.len > st.batch_rows) return error.InvalidInklingWindows;
        var segs: [st.batch_rows]fwd.Segment = undefined;
        var prefix_segs: [st.batch_rows]fwd.Segment = undefined;
        var prefix_acc: [st.batch_rows]usize = undefined;
        var prefix_n: usize = 0;
        var tree_idx: [st.batch_rows]usize = undefined;
        var tree_n: usize = 0;
        for (windows, paths, 0..) |w, path, i| {
            const cache = try self.cacheOf(w.stream);
            for (segs[0..i]) |prev| if (prev.cache == cache) return error.UnsupportedInklingWindow;
            const rows = w.rows();
            if (cache.pending == null or cache.pending.? != rows) return error.UnsupportedInklingWindow;
            if (w.parents) |ps| {
                if (ps.len != rows) return error.UnsupportedInklingWindow;
                if (cache.pending_has_tree) {
                    if (!std.mem.eql(i32, ps, cache.pending_parents[0..rows])) return error.UnsupportedInklingWindow;
                } else if (!st.isChain(ps)) return error.UnsupportedInklingWindow;
            }
            try st.validateKeepPath(rows, if (cache.pending_has_tree) cache.pending_parents[0..rows] else null, path);
            segs[i] = .{ .cache = cache, .rows = rows };
            if (st.isPrefixPath(path)) {
                prefix_segs[prefix_n] = segs[i];
                prefix_acc[prefix_n] = path.len;
                prefix_n += 1;
            } else {
                tree_idx[tree_n] = i;
                tree_n += 1;
            }
        }
        if (windows.len == 0) return;
        const seq = self.nextCommitSeq();
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = self.model.queue.commandBuffer();
            const e = cb.compute(.concurrent);
            fwd_ops.commitHistories(self.model, e, prefix_segs[0..prefix_n], prefix_acc[0..prefix_n]);
            for (tree_idx[0..tree_n]) |i| segs[i].cache.encodeCommitPath(e, paths[i], &self.model.tree);
            e.end();
            cb.commit();
            self.commit_cb = cb.retain();
            self.commit_active_seq = seq;
        }
        for (segs[0..windows.len]) |seg| seg.cache.commit_seq = seq;
        for (segs[0..windows.len], paths) |seg, path| {
            try seg.cache.finishCommitPath(path);
            const last = path[path.len - 1];
            if (seg.cache.logits_gen == self.verify_gen) {
                const all = self.scratch.logits_all.slice(f32, st.batch_rows * self.vocab());
                @memcpy(seg.cache.logits.slice(f32, self.vocab()), all[(seg.cache.logits_base + last) * self.vocab() ..][0..self.vocab()]);
            }
        }
    }

    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) !void {
        _ = ptr;
        for (requests) |r| if (r.depth != 0 or r.lanes != null or r.plan != null) return error.InklingHasNoDraftHead;
    }

    fn heldFn(_: *anyopaque, _: *lanes.Stream, out: []u32) !void {
        if (out.len > 0) return error.InklingDraftsNotHeld;
    }

    fn releaseFn(ptr: *anyopaque, stream: *lanes.Stream) void {
        const self = cast(ptr);
        self.ring.drain() catch |err| if (!builtin.is_test) std.log.err("inkling2_loop flight at release: {s}", .{@errorName(err)});
        self.settleCommit() catch |err| if (!builtin.is_test) std.log.err("inkling2_loop commit at release: {s}", .{@errorName(err)});
        if (self.caches.fetchRemove(stream)) |entry| {
            const cache = entry.value;
            if (!cache.commit_failed and cache.pending != null) cache.rollback() catch |err| std.log.err("inkling2_loop rollback at release: {s}", .{@errorName(err)});
            self.held -= st.cacheBytes(cache.capacity);
            cache.deinit();
            self.gpa.destroy(cache);
            if (self.room) |r| r.fit(r.ctx, self.options.budget - self.held, null, &.{});
        }
    }

    pub fn snapBytes(ptr: *anyopaque, at: u32) u64 {
        const self = cast(ptr);
        return snapshot.bytes(at) + if (self.drafter) |d| d.snapBytes(at) else 0;
    }

    pub fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
        const self = cast(ptr);
        try self.ring.drain();
        try self.settleCommit();
        const stream: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
        const cache = try self.cacheOf(stream);
        if (cache.len != at or cache.pending != null) return error.SnapshotOutOfStep;
        if (self.prepared) try snapshot.syncQueue(self.model.queue);
        const snap = try self.gpa.create(SavedSnap);
        errdefer self.gpa.destroy(snap);
        snap.* = .{ .target = try snapshot.save(self.model.device, self.model.queue, cache) };
        errdefer snap.target.free();
        if (self.drafter) |d| {
            snap.drafter = try d.saveSnap(stream, at, cache.tap, self.tap_gen);
        }
        return snap;
    }

    pub fn snapRestore(_: *anyopaque, _: ?*anyopaque, _: *anyopaque) anyerror!void {
        return error.BackendRestores;
    }

    pub fn snapDrop(ptr: *anyopaque, saved: *anyopaque) void {
        const snap: *SavedSnap = @ptrCast(@alignCast(saved));
        snap.free();
        cast(ptr).gpa.destroy(snap);
    }
};

fn gib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 30);
}

test "profiler reads TF_INK2_PROF from the process environment" {
    const sys = @import("sys");
    const name = "TF_INK2_PROF";
    const previous = if (sys.getenv(name)) |raw| try std.testing.allocator.dupeSentinel(u8, raw, 0) else null;
    defer {
        if (previous) |saved| {
            _ = sys.env.setenv(name, saved.ptr, 1);
            std.testing.allocator.free(saved);
        } else {
            _ = sys.env.unsetenv(name);
        }
    }
    _ = sys.env.unsetenv(name);
    try std.testing.expect(!try Metal.profilingEnabled());
    _ = sys.env.setenv(name, "", 1);
    try std.testing.expect(!try Metal.profilingEnabled());
    _ = sys.env.setenv(name, "0", 1);
    try std.testing.expect(!try Metal.profilingEnabled());
    _ = sys.env.setenv(name, "1", 1);
    try std.testing.expect(try Metal.profilingEnabled());
    _ = sys.env.setenv(name, "bad", 1);
    try std.testing.expectError(error.InvalidEnvironment, Metal.profilingEnabled());
}
